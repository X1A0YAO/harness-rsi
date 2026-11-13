# 分页文件配置完成；未重启，D盘尚未运行

2026-11-13，研究者明确批准：D盘新增固定16 GiB分页文件，C盘保留系统管理，
不自动重启、不加载模型、不训练。原始指令见 [AUTHORIZATION.md](AUTHORIZATION.md)。

**北京时间19:24:16配置写入成功。随后独立只读核验与脚本内回读均通过：**

| 项目 | 最终配置 |
|---|---|
| 自动管理所有驱动器 | 关闭，以明确选择各卷；不代表禁用所有分页文件 |
| C:\pagefile.sys | InitialSize=0、MaximumSize=0：系统管理 |
| D:\pagefile.sys | InitialSize=16384、MaximumSize=16384：固定16 GiB |
| 注册表PagingFiles类型 | REG_MULTI_SZ |
| 其他设置、应用、模型和训练 | 未操作 |
| 重启 | 未执行；系统启动时间与变更前相同 |

运行状态与配置分开核验：当前Win32_PageFileUsage仍仅报告C盘28757 MiB，
没有D盘运行项。因此不能宣称可用提交额度已经增加16 GiB或加载问题已解决。
新分页文件需在研究者之后自行安排重启后再核验；本轮没有发起重启，也没有模型
加载、前向、训练或GPU操作。Windows配置与运行状态的区别见
[Microsoft官方说明](https://learn.microsoft.com/en-us/windows/win32/cimwin32prov/win32-pagefilesetting)。

## 实际实施与完整失败记录

1. 界面自动化runtime连续两次初始化失败，未发送任何UI输入。改用Windows内置配置接口。
2. 第一版WMI Set-WmiInstance写入报“对象或属性已存在”。脚本恢复原自动管理配置，
   回读为true与 `?:\pagefile.sys`，未重启。原始代码、RESULT及ROLLBACK全部保留。
3. corrected版显式指定UpdateOrCreate后仍报“对象的当前状态使该操作无效”。再次恢复
   原始配置并核验，不将失败写作成功。错误未提供足以进一步归因的完整对象上下文。
4. atomic_config版改为一次写入已文档化的PagingFiles配置值：
   `C:\pagefile.sys 0 0` 和 `D:\pagefile.sys 16384 16384`。
   随后注册表与Win32_PageFileSetting均返回目标值，状态 `PASS_CONFIGURED_NO_RESTART`。

三个实际执行进程均通过标准RunAs请求提升权限；管理员提示交由用户确认，脚本记录
提升后的管理员状态。没有绕过UAC、改变安全设置或设置全局PowerShell执行策略。
每次写入前重新检查原始配置、D盘空闲空间及源码哈希，失败版记录和回滚证据没有覆盖。
更正实现是在同一明确批准的配置范围内排除接口错误，没有改变目标分页大小。

Microsoft说明Win32_PageFileSetting属性对应PagingFiles注册表配置；其系统管理
WMI示例使用InitialSize=0、MaximumSize=0。参见
[属性映射](https://learn.microsoft.com/en-us/windows/win32/cimwin32prov/win32-pagefilesetting)和
[系统管理示例](https://learn.microsoft.com/en-us/azure/virtual-machines/enable-nvme-temp-faqs)。
不采用该Azure文档的磁盘格式化或临时盘操作。

## 核验与后续

- [VERIFICATION.json](VERIFICATION.json)：独立读取最终配置、注册表类型、运行状态及启动时间。
- [atomic_config/RESULT.json](atomic_config/RESULT.json)：成功状态，零重启、零模型、零训练。
- [atomic_config/ADMIN_AFTER.json](atomic_config/ADMIN_AFTER.json)：两个卷的完整回读。
- BEFORE.json、两次ROLLBACK.json及各源码保留，以便检查与回退。

当前任务的配置部分完成；运行时激活与模型可用性尚未验证。用户保存工作并自行重启后，
先只读检查D盘实际分配是否为16384 MiB、C盘是否仍为系统管理，以及真实提交余量。
不得把配置成功当作恢复模型/训练的授权。本轮未运行任何实验。
