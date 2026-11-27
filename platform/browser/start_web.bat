@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0..\.."
echo [Tableturf Studio] 正在启动网页版监视与热控制后台...
uv run python platform/browser/server.py %*
if errorlevel 1 (
    echo.
    echo [Tableturf Studio] 服务异常退出，请查看上方日志信息。
    pause
)
