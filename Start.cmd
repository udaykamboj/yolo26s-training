@echo off
setlocal DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0bootstrap.ps1" %*
set "portableExitCode=%ERRORLEVEL%"
if not "%portableExitCode%"=="0" pause
exit /b %portableExitCode%
