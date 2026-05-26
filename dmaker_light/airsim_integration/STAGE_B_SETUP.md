# Stage B: real ProjectAirSim renders for the UAV swarm experiment

This guide takes you from a clean Windows install to a running ProjectAirSim
Blocks instance that captures multi-view ground-vehicle images for the
D-MAKER paper.  Stages 1-3 require GUI / interactive steps; stages 4-6 are
fully scripted.

## Pre-flight checks

* Free disk space:  at least **150 GB**
  - Unreal Engine 5.7:    ~50 GB
  - Visual Studio + SDK:  ~25 GB
  - Editor symbols (opt): ~30 GB
  - Build artifacts:      ~30 GB
* Free RAM during build:  at least **16 GB**
* Working internet:        Epic CDN (cdn1.epicgames.com), GitHub, microsoft.com

## Stage 1.  Visual Studio 2022 Build Tools + MSVC 14.39

1. Download the offline-capable installer (small bootstrap):

   https://aka.ms/vs/17/release/vs_BuildTools.exe

2. Run as Administrator.  In the installer GUI:
   * Check **"Desktop development with C++"** workload
   * Open the **"Individual components"** tab and check:
     - `MSVC v143 - VS 2022 C++ x64/x86 build tools (14.39)`
     - `Windows 11 SDK (10.0.22621.0)` (or latest available)
     - `.NET Framework 4.8 SDK`
     - `.NET 8.0 Runtime`
   * Click **Install** (~25 GB, ~30 min).

3. Verify by opening **"x64 Native Tools Command Prompt for VS 2022"** from
   the Start menu and running:
   ```cmd
   cl /Bv  REM should show 14.39.x.x
   nmake /?  REM should print nmake help
   ```

## Stage 2.  Epic Games Launcher + Unreal Engine 5.7

1. Download the Epic Launcher installer:

   https://store.epicgames.com/download

2. Install + log in with an Epic Games account (creating one is free).

3. In the launcher: **Library** -> **Engine Versions** -> click the
   **+** -> select **5.7.x** -> uncheck "Editor symbols for debugging"
   (saves 30 GB) -> Click **Install**.

   The download is ~50 GB and takes 30-90 minutes depending on bandwidth.

4. Locate the install folder (default
   `C:\Program Files\Epic Games\UE_5.7`).

5. Set the `UE_ROOT` environment variable:
   ```cmd
   setx UE_ROOT "C:\Program Files\Epic Games\UE_5.7"
   ```
   Close and reopen any open command prompts so the new variable is picked up.

## Stage 3.  Force MSVC 14.39 for UnrealBuildTool (UE 5.7 specific)

UE 5.7 only supports MSVC 14.39.33519 or 14.39.33523.  Newer compilers will
silently fail.

1. Create the file
   `%APPDATA%\Unreal Engine\UnrealBuildTool\BuildConfiguration.xml`
   with these contents:

   ```xml
   <?xml version="1.0" encoding="utf-8"?>
   <Configuration xmlns="https://www.unrealengine.com/BuildConfiguration">
     <WindowsPlatform>
       <CompilerVersion>14.39.33519</CompilerVersion>
     </WindowsPlatform>
   </Configuration>
   ```

   (replace 14.39.33519 with whichever 14.39 version Visual Studio installed
   for you - check `C:\Program Files\Microsoft Visual Studio\2022\BuildTools\
   VC\Tools\MSVC\` for the available folder name).

## Stage 4.  Build ProjectAirSim Sim Libs (~30 min)

From the **"x64 Native Tools Command Prompt for VS 2022"**, in the repo root:

```cmd
build.cmd simlibs_release
```

This downloads + builds NNG, Assimp, ONNX Runtime and the rest of the C++
dependencies.  Successful output ends with copies into
`unreal/Blocks/Plugins/ProjectAirSim/SimLibs/Release/`.

Run unit tests to verify the build:

```cmd
build.cmd test_simlibs_release
```

## Stage 5.  Build the UE plugin + Blocks environment (~1-2 hours)

```cmd
build.cmd blocks_development
```

This compiles the ProjectAirSim UE plugin and the Blocks editor target.
After successful completion, the editor can be launched manually:

```cmd
"%UE_ROOT%\Engine\Binaries\Win64\UnrealEditor.exe" "%CD%\unreal\Blocks\Blocks.uproject"
```

## Stage 6.  Run the D-MAKER multi-view collector

While the Blocks editor is running and the level is in **Play** mode:

```cmd
python -m dmaker_light.airsim_integration.collect_multiview ^
    --num-targets 200 ^
    --output data/airsim_renders
```

This writes `target_NNNN_uavK.png` plus `target_NNNN_label.txt` for K=0..5
into `data/airsim_renders/`.  Re-run the standard training and inference
scripts pointing at this directory:

```cmd
python -m dmaker_light.train.train_resnet18 ^
    --data-root data/airsim_renders ^
    --output checkpoints_airsim
```

(You will need to add a small adapter that loads the rendered PNGs the same
way `train.data_loader.CIFARVehicleMultiView` loads CIFAR images; the
scaffolding is already in place in `airsim_integration/collect_multiview.py`.)

## What does Stage B add over the synthetic CIFAR pipeline?

The synthetic pipeline (Stage A v2 in `train.data_loader`) reproduces every
qualitative finding of the paper using CIFAR-vehicles + per-UAV deterministic
view transforms.  Stage B replaces the view transforms with real UE5 6-DoF
camera renders, which:

* exhibit photo-realistic shadows, occlusions, and motion blur;
* produce reliability variations driven by viewing geometry rather than
  artificial Gaussian noise;
* are the closest possible match to the "AirSim simulation platform"
  language used in Section 5.1.1 of the paper.

The fusion algorithm and metrics are identical between stages.  Stage B
exists to provide a paper-grade demo when reviewers question the realism
of Stage A v2.

## Troubleshooting

**`cl.exe : fatal error C1083: Cannot open include file: 'corecrt.h'`**
You ran `build.cmd` from a normal Powershell.  Use the *x64 Native Tools
Command Prompt* shortcut.

**`UE_ROOT not set`**
The `setx` change requires a fresh terminal.  Close all command prompts
and reopen.

**Random `LNK1104: cannot open file ...` during link**
Antivirus is intercepting `.obj` writes.  Add the repo and the UE
installation folder to the antivirus exclusion list.

**`UnrealEditor.exe` crashes on startup**
Usually a Sim Libs DLL was built against a different MSVC than the plugin.
Run `build.cmd clean` and rebuild from Stage 4.
