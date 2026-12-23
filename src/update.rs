//! 自动更新已禁用：`ai00-engine` 随 Ai00-X 桌面客户端一起分发与更新，启动时不访问 GitHub，
//! 也不会替换自身二进制。

use anyhow::bail;

/// 保留接口：启动时不检查新版本。
pub fn notice() {}

/// Self-update is disabled: the engine is versioned and updated with the Ai00-X client.
pub fn run(_check: bool) -> anyhow::Result<()> {
    bail!("ai00-engine is updated together with the Ai00-X desktop client")
}
