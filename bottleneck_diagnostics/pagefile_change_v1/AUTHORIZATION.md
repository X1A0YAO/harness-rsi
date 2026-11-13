# Explicit pagefile configuration authorization

User instruction, 2026-11-13:

> 看来需要先稳定分页文件。按之前的方案，在D盘新增固定16GiB分页文件，保留C盘系统管理，不自动重启，也不要加载模型或训练。需要我操作管理员确认时告诉我。

Scope: disable automatic selection of all drives; explicitly keep C:\pagefile.sys
system-managed (InitialSize=MaximumSize=0) and configure D:\pagefile.sys with both
sizes 16384 MiB. No other OS settings, app closures, restart, GPU/model load or
training. Preserve before/after state and report runtime activation separately.

The Windows Computer Use runtime failed twice during initialization with
`failed to prepare MXC sandbox: permission path cannot be represented losslessly`.
No UI input was issued. The fallback uses built-in Windows WMI configuration APIs,
with privilege elevation left to the user through the standard UAC prompt.
The approved scope is unchanged. The script defaults to dry-run, verifies its
reviewed SHA256 and expected initial state, and reads back both drive settings.
If a write or validation fails, it attempts to restore the captured original
configuration and records the result, without reboot or an automatic second attempt.

Primary references:
- [Microsoft: pagefile settings apply at startup; configuration differs from runtime usage](https://learn.microsoft.com/en-us/windows/win32/cimwin32prov/win32-pagefilesetting).
- [Microsoft: WMI example using InitialSize=0 and MaximumSize=0 for system-managed sizing](https://learn.microsoft.com/en-us/azure/virtual-machines/enable-nvme-temp-faqs).
  The Azure-specific disk management guidance is not applied to this workstation.
