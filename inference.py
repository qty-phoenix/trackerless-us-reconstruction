"""Image-only full-scan inference shared by the adapted baselines."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from geometry import (ScanPrediction, calibration_tensors, image_points,
                      iter_pixel_ddfs, landmark_ddfs)
from models_longterm import LongTermEfficientNet, pair_samples, euler_xyz_to_matrix
from training import select_device


def read_window(frames, start, stop, size, device, *, quantize=False):
    x = torch.as_tensor(np.asarray(frames[start:stop]).copy(), device=device).float()
    if not quantize:
        x.div_(255.)
    x = F.interpolate(x[:, None], size=size, mode='bilinear', align_corners=False).squeeze(1)
    return x.round_().div_(255.) if quantize else x


def _window_starts(n, window, stride):
    """Return deterministic starts including a final tail-aligned window."""
    if n < 2 or window < 2:
        raise ValueError('Require at least two scan and input frames')
    if not 1 <= stride < window:
        raise ValueError('Window stride must be in [1, window-1]')
    if n <= window:
        return [0]
    starts = list(range(0, n - window + 1, stride))
    if starts[-1] != n - window:
        starts.append(n - window)
    return starts


def stitch_windows(n, window, predict_window):
    """Anchor each window on an already placed frame; cover short scans and tail.

    predict_window(start, stop) returns K first-frame-relative tool transforms.
    Shared policy: stride K-1, final overlapping window, retain existing frames.
    Long-Term uses its (0,j) predictions, preserving within-window long-range edges.
    """
    global_t = torch.eye(4, dtype=torch.float64).repeat(n, 1, 1)
    starts = _window_starts(n, window, window - 1)
    placed = 0
    for start in starts:
        stop = min(start + window, n)
        relative = predict_window(start, stop).detach().cpu().double()
        if relative.shape != (stop - start, 4, 4) or not torch.isfinite(relative).all():
            raise ValueError('Invalid window transforms')
        for index in range(max(start + 1, placed + 1), stop):
            global_t[index] = global_t[start] @ relative[index - start]
        placed = max(placed, stop - 1)
    return global_t


def stitch_window_edges(n, window, predict_window, stride):
    """Fuse all overlapping adjacent-edge predictions, then compose a trajectory.

    ``predict_window`` may return either ``[K,4,4]`` or ``[S,K,4,4]``
    first-frame-relative transforms.  The latter exposes independent generative
    samples.  Rotation matrices are converted to the CAT-Flow continuous 6-D
    representation before averaging and are projected back onto SO(3); raw 4x4
    matrices are never averaged.
    """
    from baselines.cat_flow.models import matrix_to_pose9, pose9_to_matrix

    starts = _window_starts(n, window, stride)
    edge_sum = torch.zeros(n - 1, 9, dtype=torch.float64)
    edge_count = torch.zeros(n - 1, 1, dtype=torch.float64)
    for start in starts:
        stop = min(start + window, n)
        relative = predict_window(start, stop).detach().cpu().double()
        if relative.ndim == 3:
            relative = relative[None]
        expected = (relative.shape[0], stop - start, 4, 4)
        if tuple(relative.shape) != expected or not torch.isfinite(relative).all():
            raise ValueError('Invalid window transforms')
        adjacent = torch.linalg.inv(relative[:, :-1]) @ relative[:, 1:]
        pose = matrix_to_pose9(adjacent)
        edge_sum[start:stop - 1] += pose.sum(0)
        edge_count[start:stop - 1] += relative.shape[0]
    if (edge_count == 0).any():
        raise RuntimeError('Sliding windows did not cover every scan edge')
    adjacent = pose9_to_matrix(edge_sum / edge_count)
    trajectory = [torch.eye(4, dtype=torch.float64)]
    for edge in adjacent:
        trajectory.append(trajectory[-1] @ edge)
    return torch.stack(trajectory)


def moglo_window_transforms(motion, spatial):
    """Convert MoGLo adjacent image motions to window-first tool transforms."""
    from baselines.moglo_net.models import se3_from_vec
    from baselines.recon.models import chain_relative

    adjacent_image = se3_from_vec(motion)
    window_image = chain_relative(adjacent_image)
    return spatial @ window_image @ torch.linalg.inv(spatial)


class Predictor:
    def __init__(self, checkpoint, device='cuda', method=None, rigid_only=False,
                 online_epochs=None, cat_flow_stitching=None, window_stride=None,
                 ode_samples=None, zero_noise=None, cat_longterm_window_edges=None):
        self.device = select_device(device)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.config = dict(saved.get('config', saved.get('args', {})))
        inferred = saved.get('method', self.config.get('method', 'longterm'))
        if method is not None and method != inferred:
            raise ValueError(f'Checkpoint method {inferred} does not match {method}')
        self.method = inferred
        self.cat_longterm_window_edges = cat_longterm_window_edges or 'direct'
        if cat_longterm_window_edges is not None and (
                inferred != 'cat_flow' or self.config.get('pose_head') != 'longterm'):
            raise ValueError('CAT Long-Term window-edge overrides require a CAT Long-Term checkpoint')
        if self.cat_longterm_window_edges not in ('direct', 'adjacent'):
            raise ValueError(f'Unknown CAT Long-Term window edges: {self.cat_longterm_window_edges}')
        self.rigid_only = rigid_only
        if online_epochs is not None:
            if self.method != 'recon' or online_epochs < 0:
                raise ValueError('--online-epochs applies only to RecON and must be nonnegative')
            self.config['online_epochs'] = online_epochs
        cat_overrides = (cat_flow_stitching is not None or window_stride is not None or
                         ode_samples is not None or zero_noise is not None)
        if cat_overrides and self.method != 'cat_flow':
            raise ValueError('CAT-Flow inference overrides require a CAT-Flow checkpoint')
        if cat_flow_stitching is not None:
            self.config['inference_stitching'] = cat_flow_stitching
        if window_stride is not None:
            self.config['inference_window_stride'] = window_stride
        if ode_samples is not None:
            self.config['inference_ode_samples'] = ode_samples
        if zero_noise is not None:
            self.config['inference_zero_noise'] = zero_noise
        self.window = self.config.get('num_samples', 10 if self.method == 'longterm' else 4)
        self.size = self.config.get('height', 120), self.config.get('width', 160)
        if self.method == 'cat_flow':
            self.cat_pose_head = self.config.get('pose_head', 'flow')
            if self.cat_pose_head in ('local_pair', 'inplane_residual') and cat_overrides:
                raise ValueError('CAT local-pair inference composes adjacent edges without ODE or window fusion')
            self.cat_flow_stitching = self.config.get('inference_stitching', 'anchor')
            self.window_stride = int(self.config.get('inference_window_stride', self.window - 1))
            self.ode_samples = int(self.config.get('inference_ode_samples', 1))
            self.zero_noise = bool(self.config.get('inference_zero_noise', False))
            if self.cat_flow_stitching not in ('anchor', 'edge'):
                raise ValueError('CAT-Flow inference_stitching must be anchor or edge')
            if not 1 <= self.window_stride < self.window:
                raise ValueError('CAT-Flow inference_window_stride must be in [1, num_samples-1]')
            if self.ode_samples < 1:
                raise ValueError('CAT-Flow inference_ode_samples must be positive')
            if self.cat_flow_stitching == 'anchor' and self.window_stride != self.window - 1:
                raise ValueError('A custom window stride requires CAT-Flow edge stitching')
            if self.cat_flow_stitching == 'anchor' and self.ode_samples != 1:
                raise ValueError('Multiple ODE samples require CAT-Flow edge stitching')
            if self.cat_pose_head == 'longterm' and (self.cat_flow_stitching != 'anchor'
                                                    or self.zero_noise):
                raise ValueError('CAT Long-Term uses deterministic anchor stitching')
        if self.method == 'longterm':
            self.model = LongTermEfficientNet(num_samples=self.window)
        elif self.method == 'moglo_net':
            from baselines.moglo_net.models import build_model
            self.model = build_model(self.config | {'num_samples': self.window})
        elif self.method == 'nr_rec_fus':
            from baselines.nr_rec_fus.train import build_model
            self.model = build_model(self.config)
        elif self.method == 'recon':
            from baselines.recon.models import RecON
            self.model = RecON(imagenet_pretrained=False)
        elif self.method == 'dc2_net':
            from baselines.dc2_net.models import DC2Net
            self.model = DC2Net(tuple(self.config.get('model_layers', (3, 4, 6, 3))),
                                self.config.get('groups', 32),
                                self.config.get('base_width', 4), self.config.get('dc2_head_layout', 'linear'))
        elif self.method == 'dcl_net':
            from baselines.dcl_net.models import DCLNet
            self.model = DCLNet()
        elif self.method == 'two_frame_cnn':
            from baselines.two_frame_cnn.models import TwoFrameCNN
            self.model = TwoFrameCNN(self.config.get('dropout', .25),
                                     self.config.get('height', 128),
                                     self.config.get('width', 128))
        elif self.method == 'plppi':
            from baselines.plppi.models import build_model
            self.model = build_model(self.config)
        elif self.method == 'cat_flow':
            from baselines.cat_flow.models import CATFlowModel
            self.model = CATFlowModel(self.config)
        else:
            raise ValueError(f'Unknown method {self.method}')
        self.model.load_state_dict(saved.get('model_ema', saved['model']))
        self.model.to(self.device).eval()
        self.online_bank = saved.get('online_bank')
        self.recon_initial_state = saved['model'] if self.method == 'recon' else None

    def predict_scan(self, frames, data_path_calib):
        if len(frames.shape) != 3 or tuple(frames.shape[1:]) != (480, 640) or np.dtype(frames.dtype) != np.uint8:
            raise ValueError('Expected uint8 frames [N,480,640]')
        if self.method == 'recon':
            return self._predict_recon(frames, data_path_calib)
        if self.method in ('dc2_net', 'dcl_net'):
            return self._predict_mean_motion(frames, data_path_calib)
        if self.method == 'two_frame_cnn':
            return self._predict_two_frame_cnn(frames, data_path_calib)
        if self.method == 'plppi':
            return self._predict_plppi(frames, data_path_calib)
        if self.method == 'cat_flow' and self.cat_pose_head in ('local_pair', 'inplane_residual'):
            return self._predict_cat_local_pairs(frames, data_path_calib)

        moglo_spatial = None
        if self.method == 'moglo_net':
            _, moglo_spatial = calibration_tensors(data_path_calib, self.device,
                                                    dtype=torch.float32)
        cat_spatial = None
        if self.method == 'cat_flow' and self.cat_pose_head != 'longterm':
            _, cat_spatial = calibration_tensors(data_path_calib, self.device,
                                                  dtype=torch.float32)

        def window_prediction(start, stop):
            x = read_window(frames, start, stop, self.size, self.device)
            length = len(x)
            if length < self.window:
                x = torch.cat((x, x[-1:].expand(self.window - length, -1, -1)))
            if self.method == 'longterm' or (
                    self.method == 'cat_flow' and self.cat_pose_head == 'longterm'):
                transforms = euler_xyz_to_matrix(self.model(x[None]))[0]
                pairs = pair_samples(self.window, self.window - 1)
                if self.cat_longterm_window_edges == 'adjacent':
                    from baselines.recon.models import chain_relative
                    adjacent_edges = pairs[:, 1] - pairs[:, 0] == 1
                    return chain_relative(transforms[adjacent_edges])[:length]
                relative = transforms[pairs[:, 0] == 0]
            elif self.method == 'moglo_net':
                spatial_model = self.config.get('model') == 'moglo_spatial'
                if spatial_model and self.config.get('frame_cache'):
                    x = x.mul(255).round_().div_(255.)
                scale = torch.as_tensor(self.config['motion_scale'], device=self.device, dtype=x.dtype)
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                    enabled=spatial_model and self.device.type == 'cuda' and self.config.get('amp', False)):
                    predictions, _, _ = self.model(x[None, :, None])
                motion = predictions.float().mean(1)[0] * scale
                return moglo_window_transforms(motion, moglo_spatial)[:length]
            elif self.method == 'cat_flow':
                from baselines.cat_flow.models import chain_pose_deltas
                # Match the uint8 cache used in training exactly, then use a
                # deterministic per-window noise draw for auditable ODE sampling.
                x = x.mul(255).round_().div_(255)
                generator = torch.Generator(device=self.device)
                generator.manual_seed(int(self.config.get('seed', 0)) + start * 1000003 + length)
                pose = self.model.sample(
                    x[None], self.config.get('ode_steps', 50), generator,
                    0. if self.zero_noise else self.config.get('flow_noise_sigma', 1.),
                    num_samples=self.ode_samples)[0]
                window_image = chain_pose_deltas(
                    pose, self.config.get('translation_scale_mm', 1.))
                window_tool = cat_spatial @ window_image @ torch.linalg.inv(cat_spatial)
                return window_tool[..., :length, :, :]
            else:
                from baselines.nr_rec_fus.models.rigid_pose import se3_from_vec
                relative = se3_from_vec(self.model.rigid(x[None]))[0]
            identity = torch.eye(4, device=self.device)[None]
            return torch.cat((identity, relative))[:length]

        with torch.no_grad():
            if self.method == 'cat_flow' and self.cat_flow_stitching == 'edge':
                global_t = stitch_window_edges(len(frames), self.window, window_prediction,
                                               self.window_stride)
            else:
                global_t = stitch_windows(len(frames), self.window, window_prediction)
            scale, spatial = calibration_tensors(data_path_calib, dtype=torch.float64)
            prediction = ScanPrediction(global_t, scale, spatial)
            if self.method == 'nr_rec_fus' and not self.rigid_only:
                self._refine_scan(prediction, frames, data_path_calib)
        return prediction

    @torch.no_grad()
    def _predict_cat_local_pairs(self, frames, data_path_calib):
        """Predict every adjacent transform once, then compose the trajectory."""
        from baselines.recon.models import chain_relative

        edge_count = len(frames) - 1
        batch_size = int(self.config.get('inference_batch_size', 32))
        if edge_count < 1 or batch_size < 1:
            raise ValueError('CAT local-pair inference requires at least two frames and a positive batch size')
        cache_size = tuple(self.config.get('frame_cache_size', self.size))
        inplane = self.cat_pose_head == 'inplane_residual'
        quantize = bool(self.config.get('frame_cache')) and not inplane
        predictions = []
        for start in range(0, edge_count, batch_size):
            stop = min(start + batch_size, edge_count)
            value = read_window(frames, start, stop + 1, cache_size, self.device, quantize=quantize)
            if inplane:
                # The frozen initializer uses the archived TwoFrameCNN inference input.
                value = value.mul(255).round_().div_(255)
            if cache_size != self.size:
                value = F.interpolate(value[:, None], size=self.size, mode='bilinear',
                                      align_corners=False).squeeze(1)
            prediction = self.model(value[None])
            if inplane:
                prediction, _ = prediction
            predictions.append(prediction[0].cpu().double())
        transforms = torch.cat(predictions)
        if not inplane:
            transforms = euler_xyz_to_matrix(transforms)
        if not torch.isfinite(transforms).all():
            raise ValueError('Non-finite CAT local-pair transforms')
        scale, spatial = calibration_tensors(data_path_calib, dtype=torch.float64)
        trajectory = chain_relative(transforms)
        if inplane:
            trajectory = spatial @ trajectory @ torch.linalg.inv(spatial)
        return ScanPrediction(trajectory, scale, spatial)

    def _predict_two_frame_cnn(self, frames, data_path_calib):
        """Predict every adjacent image transform and compose the scan trajectory."""
        from baselines.recon.models import chain_relative, dof_to_matrix
        n = len(frames)
        if n < 2:
            raise ValueError('A scan needs at least two frames')
        batch_size = self.config.get('inference_batch_size', 64)
        predictions = []
        with torch.no_grad():
            for start in range(0, n - 1, batch_size):
                stop = min(start + batch_size, n - 1)
                value = read_window(frames, start, stop + 1, self.size, self.device)
                # Match the uint8 cache used for formal training exactly.
                value = value.mul(255).round_().div_(255)
                pairs = torch.stack((value[:-1], value[1:]), 1)
                predictions.append(self.model(pairs))
            motion = torch.cat(predictions)
            motion = torch.cat((motion[:, :3], torch.deg2rad(motion[:, 3:])), -1)
            global_image = chain_relative(dof_to_matrix(motion))
            _, spatial = calibration_tensors(data_path_calib, self.device,
                                              dtype=torch.float32)
            tool_global = spatial @ global_image @ torch.linalg.inv(spatial)
            scale64, spatial64 = calibration_tensors(data_path_calib, dtype=torch.float64)
        return ScanPrediction(tool_global.detach().cpu().double(), scale64, spatial64)

    @torch.inference_mode()
    def _predict_plppi(self, frames, data_path_calib):
        from baselines.cat_flow.models import matrix_to_pose9, pose9_to_matrix
        from baselines.plppi.models import motion_matrices
        from baselines.recon.models import chain_relative

        n = len(frames)
        batch_size = int(self.config.get('inference_batch_size', 8))
        if n < 2 or batch_size < 1:
            raise ValueError('PLPPI requires at least two frames and a positive inference batch')
        cached = torch.cat([
            read_window(frames, start, min(start + 64, n), self.size, self.device, quantize=True)
            for start in range(0, n, 64)
        ])
        padded = self.window - n
        if padded > 0:
            cached = torch.cat((cached, cached[-1:].expand(padded, *cached.shape[1:])))
        windows = cached.unfold(0, self.window, 1).movedim(-1, 1)
        edge_sum = torch.zeros(n - 1, 9, dtype=torch.float64)
        edge_count = torch.zeros(n - 1, 1, dtype=torch.float64)
        offsets = torch.arange(min(self.window, n) - 1)
        for start in range(0, len(windows), batch_size):
            motion, _ = self.model(windows[start:start + batch_size].contiguous())
            pose = matrix_to_pose9(motion_matrices(motion[:, :len(offsets)])).cpu().double()
            edge_indices = (torch.arange(start, start + len(pose))[:, None] + offsets).flatten()
            edge_sum.index_add_(0, edge_indices, pose.flatten(0, 1))
            edge_count.index_add_(0, edge_indices, torch.ones_like(edge_indices[:, None], dtype=torch.float64))
        if not torch.isfinite(edge_sum).all() or (edge_count == 0).any():
            raise RuntimeError('Invalid or incomplete PLPPI adjacent-edge predictions')
        image_global = chain_relative(pose9_to_matrix(edge_sum / edge_count))
        scale, spatial = calibration_tensors(data_path_calib, dtype=torch.float64)
        return ScanPrediction(spatial @ image_global @ torch.linalg.inv(spatial), scale, spatial)

    def _predict_mean_motion(self, frames, data_path_calib):
        """Aggregate every overlapping segment's mean motion on covered edges."""
        from baselines.recon.models import chain_relative, dof_to_matrix
        n = len(frames)
        if n < 2:
            raise ValueError('A scan needs at least two frames')
        window = self.window
        starts = list(range(max(1, n - window + 1)))
        batch_size = self.config.get('inference_batch_size', 16)
        motion_scale = torch.as_tensor(self.config['motion_scale'], device=self.device,
                                       dtype=torch.float32)
        dcl = self.method == 'dcl_net'
        motion_mean = motion_scale.new_tensor(self.config['motion_mean']) if dcl else 0
        centered_dc2 = not dcl and self.config.get('dc2_head_layout', 'linear') != 'linear'
        if centered_dc2:
            from baselines.dc2_net.models import native_dc2_motion
            scale, _ = calibration_tensors(data_path_calib, self.device, dtype=torch.float32)
            center_mm = scale @ scale.new_tensor([320.5, 240.5, 0, 1])
        predictions = []
        with torch.no_grad():
            for offset in range(0, len(starts), batch_size):
                group = []
                for start in starts[offset:offset + batch_size]:
                    value = read_window(frames, start, min(start + window, n),
                                        self.size, self.device, quantize=dcl and bool(self.config.get('frame_cache')))
                    if len(value) < window:
                        value = torch.cat((value, value[-1:].expand(window - len(value), -1, -1)))
                    group.append(value)
                estimate, _, _ = self.model(torch.stack(group))
                motion = estimate * motion_scale + motion_mean
                predictions.append(native_dc2_motion(motion, center_mm) if centered_dc2 else motion)
            estimates = torch.cat(predictions)
            edge_sum = estimates.new_zeros(n - 1, 6)
            edge_count = estimates.new_zeros(n - 1, 1)
            for estimate, start in zip(estimates, starts):
                stop = min(start + window - 1, n - 1)
                edge_sum[start:stop] += estimate
                edge_count[start:stop] += 1
            if (edge_count == 0).any():
                raise RuntimeError(f'{self.method} sliding windows did not cover every scan edge')
            motion = edge_sum / edge_count
            motion = torch.cat((motion[:, :3], torch.deg2rad(motion[:, 3:])), -1)
            adjacent = dof_to_matrix(motion)
            if dcl:
                adjacent = torch.linalg.inv(adjacent)
            global_image = chain_relative(adjacent)
            _, spatial = calibration_tensors(data_path_calib, self.device, dtype=torch.float32)
            tool_global = spatial @ global_image @ torch.linalg.inv(spatial)
            scale64, spatial64 = calibration_tensors(data_path_calib, dtype=torch.float64)
        return ScanPrediction(tool_global.detach().cpu().double(), scale64, spatial64)

    def _predict_recon(self, frames, data_path_calib):
        from baselines.recon.models import chain_relative, dof_to_matrix, unscaled_motion
        from baselines.recon.online import OnlineAdapter
        x = read_window(frames, 0, len(frames), self.size, self.device)[None]
        reco_size = self.config['reconstruction_height'], self.config['reconstruction_width']
        reco_scale, spatial = calibration_tensors(data_path_calib, self.device,
                                                   dtype=torch.float32, size=reco_size)
        adapter = OnlineAdapter(self.model, self.config, self.online_bank, self.device, reco_scale,
                                self.recon_initial_state)
        scan_seed = int(torch.as_tensor(np.asarray(frames[0])).sum()) + len(frames) * 1000003
        network_motion = adapter.predict(x, scan_seed)
        relative_image = dof_to_matrix(unscaled_motion(network_motion,
                                                        self.config['angle_scale']))[0]
        global_image = chain_relative(relative_image)
        tool_global = spatial @ global_image @ torch.linalg.inv(spatial)
        scale, spatial64 = calibration_tensors(data_path_calib, dtype=torch.float64)
        return ScanPrediction(tool_global.detach().cpu().double(), scale, spatial64)

    def _refine_scan(self, prediction, frames, data_path_calib):
        # Build one full-scan volume using only predicted geometry. Accumulate
        # sums before division, so temporal chunk size cannot change intensities.
        from baselines.nr_rec_fus.models.volume import volume_bounds, splat
        scale, _ = calibration_tensors(data_path_calib, self.device, size=self.size)
        transforms = prediction.image_global().to(device=self.device, dtype=torch.float32)
        points = scale @ image_points(*self.size, device=self.device, dtype=torch.float32)
        corners = points[:, [0, self.size[1]-1, (self.size[0]-1)*self.size[1], self.size[0]*self.size[1]-1]]
        bounds = volume_bounds((transforms @ corners)[None, :, :3], self.model.margin_mm)
        sums = weights = None
        for start in range(0, len(frames), 16):
            stop = min(start + 16, len(frames))
            x = read_window(frames, start, stop, self.size, self.device)
            positions = (transforms[start:stop] @ points)[None, :, :3]
            part, weight = splat(positions, x[None], bounds, self.model.volume_shape, return_sums=True)
            sums = part if sums is None else sums + part
            weights = weight if weights is None else weights + weight
        field = self.model.deform(sums / weights.clamp_min(1e-6))
        prediction.field = field.cpu()
        prediction.bounds = tuple(x.cpu() for x in bounds)

    def predict_ddfs(self, frames, landmark, data_path_calib, output_dir=None):
        prediction = self.predict_scan(frames, data_path_calib)
        return export_ddfs(prediction, landmark, output_dir)


def export_ddfs(prediction, landmarks, output_dir=None):
    """Return GP,GL,LP,LL; optionally use .npy memmaps for large pixel arrays."""
    shape = (len(prediction.tool_global) - 1, 3, 480 * 640)
    if output_dir is None:
        gp, lp = np.empty(shape, dtype=np.float32), np.empty(shape, dtype=np.float32)
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        gp, lp = [np.lib.format.open_memmap(output_dir / f'{key}.npy', mode='w+',
                                            dtype=np.float32, shape=shape) for key in ('GP', 'LP')]
    gl, ll = (x.cpu().numpy().astype(np.float32) for x in landmark_ddfs(prediction, landmarks))
    for i, start, global_ddf, local_ddf in iter_pixel_ddfs(prediction):
        stop = start + global_ddf.shape[-1]
        gp[i, :, start:stop] = global_ddf.cpu().numpy()
        lp[i, :, start:stop] = local_ddf.cpu().numpy()
    if output_dir is not None:
        gp.flush()
        lp.flush()
        np.save(output_dir / 'GL.npy', gl)
        np.save(output_dir / 'LL.npy', ll)
    return gp, gl, lp, ll
