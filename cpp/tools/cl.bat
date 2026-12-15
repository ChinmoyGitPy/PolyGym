@echo off
rem Run MSVC cl.exe in an x64 build environment. Dev helper for the standalone harnesses in cpp/tests;
rem the Python extension itself is built by setup.py.
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath`) do set "VSROOT=%%i"
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
cl %*
