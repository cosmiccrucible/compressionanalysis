@echo off
setlocal
set "HERE=%~dp0"
set "PYTHON=%COMPLENS_PYTHON%"
if "%PYTHON%"=="" set "PYTHON=python"
pushd "%HERE%.."
"%PYTHON%" -m complens %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
