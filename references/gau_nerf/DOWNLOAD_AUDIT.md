# GAU-NeRF 正文、SI 与源码审计

审计日期：2026-11-11。

| 材料 | 权威位置 | 状态 |
|---|---|---|
| 最终版正文 PDF | IOP / DOI `10.1088/2057-1976/ae74d7` | 已下载校验；16 页，9,502,722 bytes，SHA-256 `b80161ff5527ff3cde2f9266b6f4c1c468d146530fa1b108eab73c065be01512` |
| 最终版 JATS XML | Europe PMC / PMCID `PMC13321781` | 已下载校验；205,629 bytes，SHA-256 `61756e8d03b825cde4b8fbb52144aef485a12f7b6e322af1f8ee5a2be193990a` |
| 独立 Supplementary Information | PMC、JATS 与 IOP 文章记录 | **未发现**；JATS 中 `supplementary-material`/`media` 节点均为 0 |
| 官方代码/数据 | <https://github.com/Alphafrey946/GAU_NERF> | commit `a2b63cbe64d8477402d1fe542dc1b5fdbe79837e` 仅含一行 `# GAU_NERF`；正文声明 embargo 至 2026-12-31 |

用户要求获取 SI。PMC 页面没有 supplementary/supporting 链接，最终 JATS 含
9 幅图、5 个表，但没有补充材料节点，因此当前没有可合法下载的独立 SI。
官方仓库目前只是 embargo 占位符，不能冒充 SI 或可执行源码。2026-12-31 后
必须重新审计仓库 commit、license、代码和数据，再判断是否替换当前独立适配。

来源：

- <https://pubmed.ncbi.nlm.nih.gov/42214381/>
- <https://pmc.ncbi.nlm.nih.gov/articles/PMC13321781/>
- <https://doi.org/10.1088/2057-1976/ae74d7>
