# 项目协作与开发规则（AGENTS.md）

## 1. Git 提交规范（强制）

- **每次修改项目代码并在编译与单元测试验证通过后，必须执行一次本地 `git commit`**，确保每个改动都有清晰、可随时回滚的检查点。
- 提交前先检查 `git status`，仅暂存本次任务相关的源码/文档改动，避免误提交敏感文件（如 `esp32cam/**/secrets.h`）、本地运行配置（`host/camera-runtime.ini`）、构建输出或无关大文件。
- Commit message 简明描述本次改动目的与验证状态（例如 `feat(host): ...` / `fix(tracker): ...`）。
- 仅执行本地 `git commit`，**除非用户明确要求，不要自动 `git push`**。

## 2. 模块边界与验证

- **单摄像头逻辑**集中在 `host/singlecameramode.h/.cpp`，**双摄像头融合逻辑**集中在 `host/dualcameramode.h/.cpp`，两者保持解耦，按需独立修改。
- 修改 `host/` 代码后，在 `host/` 目录下编译 `MultiPointTracker.pro` 与 `tests\displacement_test.pro`，部署并运行 `build\run\displacement_test.exe` 确认全部通过后再提交。
