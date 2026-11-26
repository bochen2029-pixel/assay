@echo off
rem assay build - MSVC (VS2022), C++20, static CRT, /W4 with warnings as errors.
rem Produces assay.exe beside this file. Objects go to tmp\obj. No third-party libraries:
rem the only import beyond the C++ runtime is bcrypt (Windows CNG, for SHA-256).
setlocal enabledelayedexpansion
cd /d "%~dp0"
where cl >nul 2>nul
if errorlevel 1 (
  set "VCV=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
  if not exist "!VCV!" (
    set "VSWHERE=C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    for /f "usebackq tokens=*" %%i in (`""!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath"`) do set "VSDIR=%%i"
    set "VCV=!VSDIR!\VC\Auxiliary\Build\vcvars64.bat"
  )
  if not exist "!VCV!" ( echo build: vcvars64.bat not found & exit /b 1 )
  call "!VCV!" >nul 2>nul
  where cl >nul 2>nul
  if errorlevel 1 ( echo build: the MSVC compiler cl.exe is not available after vcvars64.bat & exit /b 1 )
)
if not exist tmp\obj mkdir tmp\obj
set CXXFLAGS=/nologo /c /std:c++20 /O2 /W4 /WX /permissive- /EHsc /utf-8 /MT /MP /DUNICODE /D_UNICODE /D_CRT_SECURE_NO_WARNINGS /Fotmp\obj\
set SRC=assay.cpp census.cpp dequant.cpp mcp.cpp model.cpp os.cpp selftest.cpp verbs.cpp
set OBJ=tmp\obj\assay.obj tmp\obj\census.obj tmp\obj\dequant.obj tmp\obj\mcp.obj tmp\obj\model.obj tmp\obj\os.obj tmp\obj\selftest.obj tmp\obj\verbs.obj
cl %CXXFLAGS% %SRC% || exit /b 1
rc /nologo /fo tmp\obj\assay.res assay.rc || exit /b 1
link /nologo /SUBSYSTEM:CONSOLE /OUT:assay.exe %OBJ% tmp\obj\assay.res bcrypt.lib || exit /b 1
echo OK: assay.exe
