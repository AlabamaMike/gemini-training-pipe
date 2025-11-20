@echo off
REM Setup script for creating and initializing virtual environment on Windows

echo Setting up virtual environment for gemini-training-pipe...

REM Check if venv already exists
if exist venv (
    echo Virtual environment already exists.
    set /p RECREATE="Do you want to recreate it? (y/n) "
    if /i "%RECREATE%"=="y" (
        echo Removing existing virtual environment...
        rmdir /s /q venv
        goto create_venv
    ) else (
        echo Using existing virtual environment.
        call venv\Scripts\activate.bat
        echo Virtual environment activated.
        goto end
    )
)

:create_venv
REM Create virtual environment
echo Creating virtual environment...
python -m venv venv

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install the package
echo Installing gemini-training-pipe...
set /p INSTALL_DEV="Install with development extras? (y/n) "
if /i "%INSTALL_DEV%"=="y" (
    pip install -e ".[dev,wandb]"
) else (
    pip install -e .
)

echo.
echo Setup complete!
echo.
echo To activate the virtual environment in the future, run:
echo   venv\Scripts\activate.bat
echo.
echo The virtual environment is now active. You can start working on the project!

:end
