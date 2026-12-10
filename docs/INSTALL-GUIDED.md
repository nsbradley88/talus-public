# Guided install

One command installs Talus on a Strix Halo machine, and three more look after it afterwards:

| Command | What it does |
|---|---|
| `curl -fsSL https://raw.githubusercontent.com/nsbradley88/talus-public/main/install.sh \| bash` | Installs everything and starts `talus setup` |
| `talus setup` | Choose, add or remove models; settings |
| `talus doctor` | Checks the install, says what is wrong in plain words, fixes what it safely can |
| `talus update` | Gets the new release, rebuilds, updates the configs, runs the doctor |

Everything goes into your home directory. The installer asks before it uses `sudo` (for build tools from your
distribution), and it changes boot settings only after it has shown you the exact change and you typed `yes`.
It never reboots by itself.

## What you need

- A Strix Halo machine: Ryzen AI Max with the Radeon 8060S (gfx1151) and 128 GB of memory.
- Linux with the amdgpu driver (any current distribution has it). We test Ubuntu 24.04 and newer; the
  release machine runs Ubuntu 26.04. See [Supported distributions](#supported-distributions).
- Disk: about 9 GB for the prebuilt programs and the ROCm SDK (about 15 GB when building from source), plus the
  models you choose (20 GB to 264 GB each).
- An internet connection. No accounts or tokens are needed: every download is public.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/nsbradley88/talus-public/main/install.sh | bash
```

Press Enter to accept each suggested answer. The installer:

1. **Checks this computer**: one line per check (operating system, GPU, memory, disk, GPU access). On a computer
   without a gfx1151 GPU it stops here; `--force` continues anyway (for example to prepare a disk).
2. **Installs what it needs**: git, curl and Python from your distribution (it shows the command and asks first). With
   `--from-source` also a C/C++ compiler, then CMake, Ninja and Rust (rustup, with the version this release pins) in your
   home directory. Your shell configuration is not changed.
3. **Gets Talus and the ROCm SDK**: the source into `~/.local/share/talus/src` and AMD's ROCm SDK (TheRock wheels,
   the exact version this release was built and measured with, named in the repository's `rocm.version`) into
   `~/.local/share/talus/rocm`, a download of several GB from AMD's index
   (`https://nightly.repo.amd.com/rocm/whl-next/`). If you already have a ROCm SDK, point at it with
   `ROCM_SDK=/path/to/rocm`.
4. **Installs Talus**: the latest release's prebuilt programs from GitHub (`talus-<tag>-linux-x86_64-gfx1151.tar.gz`, checked
   against its `.sha256`). They go to `~/.local/share/talus/bin`, with the `talus` and `talus-tui` commands in `~/.local/bin`,
   and find ROCm through the link `~/.local/share/talus/rocm-sdk`, so no `LD_LIBRARY_PATH` is needed.
   `TALUS_RELEASE=<tag>` takes a particular release and `TALUS_PREBUILT_URL=<url>` another copy.
   To compile instead (about 40 minutes), use `--from-source` or `TALUS_FROM_SOURCE=1`. The installer also compiles when you
   point it at source (`TALUS_BRANCH`, `--src`, running `./install.sh` from a checkout), when this install was already built
   The compile runs one job per CPU thread, at most one per 2 GiB of *available* memory; `TALUS_JOBS=<n>` sets the
   number. When the build fails, the installer shows the first error from `~/.local/share/talus/logs/build-kernels.log`
   (a compiler killed for lack of memory gets the hint to run again with fewer jobs), and the next run starts the
   kernel build from scratch (also when the build directory was set up for another source path or ROCm SDK;
   `TALUS_KEEP_BUILD=1` keeps it).
   from source, and, after saying so, when a machine has no prebuilt programs. If it cannot reach GitHub it stops without
   changing anything.
   The releases and their assets are listed at `https://github.com/nsbradley88/talus-public/releases`.
5. **Runs `talus setup`**, below.

Run the same command again at any time: finished steps are skipped and a stopped download resumes.

## Choosing models

`talus setup` shows a report of the machine, then the seven models:

```
[2/6] Models
  #  Model                Download  Context With desktop   Answer / prompt     License
  1  Qwen3.8-27B             20 GB  256K    yes            .. / ... tok/s a    Apache-2.0
  2  Qwen3.8-Flash-Next      95 GB  256K    yes            .. / ... tok/s a    Qwen Community License 1.0
  3  GLM-5.3-Flash          118 GB  64K     headless only  .. / ... tok/s a    MIT
  4  MiMo-V2.6-Flash         98 GB  256K    tight          .. / ... tok/s a    MIT
  5  Laguna-S-2.1            73 GB  256K    yes            .. / ... tok/s a    OpenMDW-1.1
  6  DeepSeek-V4.1-Flash    264 GB  64K     headless only  .. / ... tok/s b    MIT
  7  Qwen4-35B-A3B           37 GB  256K    yes            ... / ... tok/s c   Apache-2.0
  Speeds: tokens per second in chat (answer) and reading a prompt; the letter says where they were measured:
  a: v0.1.3, GMKtec EVO-X2 desktop (Ryzen AI Max+ 395, 128 GB, about 120 W), 2K prompt
  b: 2.0, 70 W laptop (Ryzen AI Max+ 395, 128 GB), prompt speed at a 60K prompt
  c: 2.0, Framework Desktop (Ryzen AI Max+ 395, 128 GB), 2K prompt
  Models to install (numbers like 1,5 or all): [1]
```

(The real table shows each model's chat and prompt speeds, rounded, and a letter for the run they come from: a, the
v0.1.3 release run on that desktop ([RESULTS.md](RESULTS.md) has the same figures with one decimal); b, DeepSeek V4.1
Flash on 2.0 on our 70 W laptop, whose prompt figure is for a 60K prompt; c, Qwen4-35B-A3B on the 2.0 release build
on the Framework Desktop.)

- **Download** is the size with the drafters (speculative decoding), which are on by default. Since v0.1.2 that
  includes Laguna-S-2.1's DFlash drafter, our Q8_0 of poolside's drafter
  ([j2ipper/Laguna-S-2.1-DFlash-GGUF](https://huggingface.co/j2ipper/Laguna-S-2.1-DFlash-GGUF), OpenMDW-1.1).
  `--advanced` can turn the drafters off; Laguna then drafts with prompt lookup.
- **With desktop** says whether the model fits while a desktop session runs: Qwen3.8-27B, Qwen3.8-Flash-Next and
  Laguna-S-2.1 do; MiMo-V2.6-Flash is tight; GLM-5.3-Flash needs the machine without a desktop session. Under the
  table, setup also says what stops a model from fitting on your machine right now.
- One model serves at a time. Install several to switch between them in `talus-tui`.
- Qwen3.8-Flash-Next's license has a condition for businesses that offer inference as a service; setup shows it.
- From 2.0 the list has a sixth entry, **DeepSeek V4.1 Flash (Preview)**: exact output, no speed claims yet
  ([MODELS.md](MODELS.md#deepseek-v41-flash-preview)).
- From 2.0 the list also has **Qwen4-35B-A3B**, with the DFlash2 drafter by default; setup's MTP choice selects the
  model's MTP drafter instead ([MODELS.md](MODELS.md#qwen4-35b-a3b)).
- From 2.0, for Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B setup also downloads the model's vision projector
  (about 0.9 GB) so the model takes images; `--advanced` can leave it out ([MODELS.md](MODELS.md#images)).

Setup checks the free disk space before it downloads anything. Downloads come from the Hugging Face repositories
listed in [MODELS.md](MODELS.md), resume where they stopped, and are checked against the SHA-256 their repositories
publish. If you have an `HF_TOKEN` for Hugging Face rate limits, it is used, never printed and never stored.

`talus setup --advanced` asks more: the folder for the model files, the drafters on or off, Qwen3.8-27B's 4-bit
prompt weights (v3, 2.2 GB, downloaded by default; Talus uses them by default for faster prompt reading), its Fast-tier file (which did not pass our quality gate; setup warns), and whether the server should be
reachable from your network (it then makes an API key).

## System settings

GLM-5.3-Flash and MiMo-V2.6-Flash need the GPU to use more of the shared memory than Linux allows by default
([MODELS.md, System setup](MODELS.md#system-setup)). When one of them is chosen, setup shows each kernel parameter,
its current value and why it matters, then the exact change:

```
--- /dev/null
+++ /etc/default/grub.d/90-talus.cfg
+# Talus: kernel parameters for large models (written by `talus setup`).
+...
+GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT ttm.pages_limit=31457280 ttm.page_pool_size=31457280 kho=off amdgpu.lockup_timeout=10000,60000,10000,10000"
```

and the commands it would run (a backup of the boot menu first, then the new file, then `update-grub`). It
applies them only if you answer yes and then type `yes`. Answer no and it prints the lines to run yourself.
Either way it does not reboot: reboot when it suits you. On Fedora it uses `grubby`; on other boot loaders it
prints the parameters for you to add.

To undo: `sudo rm /etc/default/grub.d/90-talus.cfg && sudo update-grub`, then reboot.

## Running Talus

At the end, setup offers to install a user service (the server then starts when you log in) and to start the
server now. With `--yes` (or without a terminal) the service is installed only when you add `--service`; the
server is still started once, in the background, unless you add `--no-start`. Then:

- The API is at `http://127.0.0.1:8000/v1` (OpenAI and Anthropic compatible; see the README).
- When the server is reachable from your network, clients need the API key from `~/.config/talus/api-key`:

  ```bash
  export TALUS_API_KEY=$(cat ~/.config/talus/api-key)
  curl http://<this-machine>:8000/v1/models -H "Authorization: Bearer $TALUS_API_KEY"
  ```

  `talus-tui` reads `TALUS_API_KEY` too, and can make a new key (Server > API key).
- `talus-tui` is the dashboard: speed, memory, switching models, tuning.
- `talus start`, `talus stop` and `talus status` control the server either way: with the user service they run
  `systemctl --user start|stop talus`; without it, `talus start` runs the server in the background (log in
  `~/.local/state/talus/server.log`) and `talus stop` stops that server (it waits up to 90 s for a running request to
  finish). `talus status` says whether it runs, how it was started, its pid, port, model and health.
- `talus serve` runs the server in the terminal instead (what the service runs).
- To start the service at boot without logging in: `loginctl enable-linger`.
- GLM-5.3-Flash needs the machine without a desktop session:
  `sudo systemctl set-default multi-user.target` and a reboot (`graphical.target` undoes it).

## talus doctor

`talus doctor` prints one line per check, with what to do when something is wrong:

```
  [ ok ] Operating system               Ubuntu 26.04.1 LTS, kernel 7.0.0-38-generic
  [ ok ] GPU                            gfx1151 (Radeon 8060S) in AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S
  [ ok ] GPU memory pool                120 GiB (120 GiB needed by GLM and MiMo)
  [FAIL] Qwen3.8-27B run config         ~/.config/talus/models/qwen3.8-27b.json is missing
                                        fix: write the run config of qwen3.8-27b again
  [warn] Qwen3.8-27B files              14 GB present, 1 not checksum-verified yet
```

It checks: the operating system and kernel; the GPU and your access to it (the `render` and `video` groups); the
ROCm SDK and its version; the Talus programs and kernel library; the kernel parameters against what your models
need; free memory for each model; every model file (present, size, SHA-256; `--deep` hashes the large ones too);
any distribution ROCm files that could shadow the SDK; the drafters, draft vocabularies and prompt-weight files; each run config; the server on its port (and whether
another program holds the port); the API key file; the service; free disk; and whether a newer Talus exists.

- `talus doctor --fix` applies the fixes: downloads a missing or corrupt file again, writes a run config again,
  restarts the service, tightens a key file's permissions. It asks before each one (`--yes` to skip the
  questions). Changes that need `sudo` (joining the `render` group, kernel parameters) are shown and asked for
  separately, and boot settings always go through the same show-the-change, type-`yes` step as setup.
- `talus doctor --report` prints a report to paste into a GitHub issue. Your home directory, user and host
  names, IP addresses and keys are removed; read it before you post it.
- `talus hw` shows only the hardware checks.

## talus update

`talus update` fetches the new release, shows what changed, installs its programs, rewrites the run configs (a changed
one is backed up next to it), offers to restart the server, and runs the doctor. An install from a prebuilt release takes
the new release's prebuilt programs, with no compiler; an install from source compiles them. `talus update --check` only says whether
there is one. Your models are not downloaded again.

## Adding and removing models

Run `talus setup` again: it offers to add models, remove models, check and repair, or change settings. For scripts:

```bash
talus setup --add laguna            # numbers, ids or short names: 1,5  27b,glm  all
talus setup --remove glm
```

## Without questions

- `--yes` takes every suggested answer. It never changes boot settings unless you also give
  `--allow-system-changes`, and it installs the user service only with `--service` (before v0.1.3 `--yes`
  installed it by default).
- `install.sh` passes `--models-dir DIR`, `--no-power-profile`, `--service` and `--no-service` on to `talus setup`.
- A prebuilt install needs no compiler, CMake, Ninja or Rust: only git, curl and Python 3. `talus update` stays prebuilt on it,
  and keeps compiling on an install built from source (`TALUS_FROM_SOURCE=1` makes it compile on a prebuilt one).
- `--dry-run` prints every action (downloads with their URL, size and checksum, files it would write, commands it
  would run) and changes nothing. It works for `install.sh`, `talus setup`, `talus doctor --fix` and `talus update`.

```bash
curl -fsSL https://raw.githubusercontent.com/nsbradley88/talus-public/main/install.sh | bash -s -- --yes
# the same, models on another disk, with the service:
curl -fsSL https://raw.githubusercontent.com/nsbradley88/talus-public/main/install.sh | bash -s -- --yes --models-dir /data/models --service
```

## Where everything goes

| Path | What |
|---|---|
| `~/.local/share/talus/src` | the Talus source |
| `~/.local/share/talus/rocm` | the ROCm SDK |
| `~/.local/share/talus/rocm-sdk` | a link to the ROCm SDK the programs use |
| `~/.local/share/talus/bin` | the programs and the kernel library |
| `~/.local/share/talus/models/<model>` | model files (or the folder you chose) |
| `~/.config/talus/setup.json` | what is installed and where |
| `~/.config/talus/models/<model>.json` | one run config per model (the server's control directory) |
| `~/.config/talus/api-key` | only when the server is reachable from the network |
| `~/.config/systemd/user/talus.service` | the optional service |
| `~/.local/bin/talus`, `~/.local/bin/talus-tui` | the commands |
| `~/.local/state/talus` | the server log and its process-id file |

`TALUS_HOME` moves `~/.local/share/talus` elsewhere.

**Uninstall:** if you installed the service, `systemctl --user disable --now talus`; then delete the folders above
(and the kernel-parameter file, if setup wrote one, as shown under System settings). The installer also leaves the
ROCm SDK's Python wheels in pip's cache, `~/.cache/pip` (about 1.6 GB); deleting that folder
(`rm -rf ~/.cache/pip`) removes them.

## Supported distributions

| | Distributions |
|---|---|
| Tested | Ubuntu 24.04, 26.04 (and their derivatives) |
| Handled | Ubuntu 22.04, Debian 12 and 13, Fedora 41 and newer, Arch and its derivatives, openSUSE Tumbleweed |
| Other | the installer asks you to install git, curl and Python 3 with venv (with `--from-source`, also a C/C++ compiler) yourself, then continues |

Kernel parameters are applied for you on Debian and Ubuntu (GRUB drop-in) and Fedora (`grubby`); elsewhere the
installer prints them.

## Troubleshooting

- **A source build on Fedora with distribution ROCm packages** (`rocm-hip-devel`, `hipcc`): from v0.1.4 `build.sh`
  puts the SDK's HIP headers ahead of the system's in `/usr/include/hip`, and `talus doctor` reports distribution ROCm
  files. It warns when `CPATH`, `C_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH` or `LD_LIBRARY_PATH` point at ROCm files outside
  the SDK; unset them for the build. The prebuilt programs are not affected.
- **"no AMD GPU compute device"**: the amdgpu driver is not loaded, or this is not a Strix Halo machine.
- **"you are not in the render group"**: `sudo usermod -aG render,video $USER`, then log out and back in.
- **A download stopped**: run the same command again; it resumes.
- **A Qwen3.8-Flash-Next download fails with 404, or the MiMo-V2.6-Flash drafter is refused, on v0.1.3 or older**: the
  upstream repositories changed those files. Update to v0.1.4 or newer, which downloads
  [pinned commits](MODELS.md#pinned-model-files).
- **"changed upstream since this Talus release"**: a model file on Hugging Face no longer matches the checksum this
  release expects. Nothing was downloaded; run `talus update`, or report it.
- **The ROCm version this release was built with cannot be downloaded**: the installer tries AMD's nightly index,
  then its older index, and only then offers AMD's stable ROCm 10.1.0 instead (not the version this release was
  measured with; it should work). To use your own SDK: `ROCM_SDK=/path/to/rocm`.
- Anything else: `talus doctor`, and `talus doctor --report` for an issue.
