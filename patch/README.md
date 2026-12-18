# Patch Series: Romara Labs Fork on Upstream 4aaf34b

## Base and Result

**Upstream base (mainstream, oracle):**

`4aaf34b9868d73d60405e241e1f448428e38f941`

Repository: [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)

Date: `2026-12-18`

Commit: `fix: avoid redundant weight reloads under RAM and VRAM pressure (#2639)`

**Resulting tree after applying all patches:**

`ff2fb10b0fcf3d833b11a348ca036e985fb53d9a`

---

## Prepare and Compile

The main checkout contains the official upstream base and the patch series in `patch/`, without the fork changes applied.

Run the following commands from the repository root to compile the fork in a separate working copy:

```sh
(
    set -eu

    # Resolve the root directory of the main repository.
    repo=$(git rev-parse --show-toplevel)

    # Create a temporary working directory.
    work=$(mktemp -d)
    src="$work/src"

    # Verify the SHA-256 checksums of all patch files.
    (
        cd "$repo/patch"
        sha256sum -c SHA256SUMS
    )

    # Clone the repository without checking out a branch.
    git clone --no-checkout "$repo" "$src"

    # Check out the exact upstream base commit.
    git -C "$src" switch --detach \
        4aaf34b9868d73d60405e241e1f448428e38f941

    # Apply all patches in numerical order to the index.
    for f in "$repo"/patch/0*.patch; do
        git -C "$src" apply --index "$f"
    done

    # Verify that the resulting Git tree matches the expected hash.
    test "$(git -C "$src" write-tree)" = \
        ff2fb10b0fcf3d833b11a348ca036e985fb53d9a

    # Initialize the required submodules.
    git -C "$src" submodule update --init -- \
        ggml \
        thirdparty/libwebp \
        thirdparty/libwebm

    # Configure the Release build.
    cmake -S "$src" -B "$work/build" \
        -DCMAKE_BUILD_TYPE=Release

    # Compile the CLI and server targets using 8 parallel jobs.
    cmake --build "$work/build" \
        --config Release \
        --target sd-cli sd-server \
        --parallel 8

    # Display the location of the generated build.
    printf 'Build in %s\n' "$work/build"
)
```

### Vulkan Build

To enable Vulkan support, append the following option to the CMake configuration command:

```sh
-DSD_VULKAN=ON
```

For example:

```sh
cmake -S "$src" -B "$work/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSD_VULKAN=ON
```

**Important:** Compiling directly from the main checkout, including through the official workflow, uses only the upstream base. The fork changes are applied exclusively in the separate temporary checkout created by the script above.

---

## Contents

The patch series contains seven patches applied in numerical order:

| Patch | Files | Description |
|---|---:|---|
| `0001-backend-only-server` | 15 | Removal of WebUI submodule, pnpm/Node build steps in CMake/Docker/CI, and backend-only index route/docs |
| `0002-server-sse-streaming` | 6 | Image (`/v1/images/generations`) and video (`/sdcpp/v1/vid_gen`) SSE streaming via `sd_ctx_set_progress_callback` |
| `0003-server-png-response-overhead` | 8 | `--png-compression-level` server option wired through `media_io` and DGL `image::encode` (`png_compression`) |
| `0004-krea2-vulkan-param-transform-and-loader` | 12 | Krea2 native MROPE, load-time `.scale` `+1` `ParamTransform` in `weight_reader`/`Residency`, Krea2 Vulkan VAE `conv2d_direct`, Wan VAE single-frame 2D fast path, and `ModelLoader` per-buffer locking/condvar wait |
| `0005-audio-vae-compute-context-release` | 2 | Release of the audio VAE compute context in LTX and MiniMax-H3 audio VAEs |
| `0006-comfyui-gguf-layout-and-int-metadata` | 2 | ComfyUI-GGUF `comfy.gguf.orig_shape.*` layout reshaping and `read_gguf_int_metadata` |
| `0007-cliproj-minimax-h3-video-and-image` | 19 | `--cliproj` CLI/API/DGL/server support with dynamic `tap` (Safetensors and GGUF `clipproj.tap`), quantized `W` / FP16 residual MLP, MiniMax-H3 empty-prompt fallback, and updated `docs/dgl-builtins.md`, alongside upstream `ClipProjConnector` (`--embeddings-connectors`) |

**Patch organization**

Patches are ordered `0001` through `0007` and must be applied sequentially in numerical order (`src/dgl/bindings/registration.cpp` is updated by both `0003` and `0007`).

---

## Verified

The following checks and tests were completed successfully on `4aaf34b9868d73d60405e241e1f448428e38f941`.

### 1. Patch Application and Git Tree

- `sha256sum -c SHA256SUMS`: passed.
- `git apply --check --cached` and `git apply --index` for all seven patches in numerical order on upstream commit `4aaf34b`: passed.
- Resulting Git tree matches the expected hash: `ff2fb10b0fcf3d833b11a348ca036e985fb53d9a`.
- `dgl-check-builtins`: passed (`docs/dgl-builtins.md` is current).

### 2. Compilation

The resulting tree was compiled cleanly for both CPU and Vulkan (`-DSD_VULKAN=ON`) configurations.

Verified targets:

- `stable-diffusion` (`libstable-diffusion.a`)
- `sd-cli`
- `sd-server`

### 3. Server and CLI Checks (CPU and Vulkan)

- `--help` lists `--cliproj` (CLI and server) and `--png-compression-level` (server).
- `--png-compression-level` accepts `0` and `9` and rejects out-of-range values (`-1`, `10`).
- `GET /` returns `200 OK` with `text/plain` body `"Stable Diffusion Server is running"`.
- `GET /sdcpp/v1/recipes` returns 108 built-in recipes with 0 catalog errors.
- Generation and streaming endpoints without a loaded model return `503`; invalid `stream` type on `/sdcpp/v1/vid_gen` returns `400`.

### 4. Isolated Functional Tests

Verified via synthetic fixtures against the compiled library:

- **GGUF (`0006`):** `read_gguf_int_metadata` reads `clipproj.tap` and `read_gguf_file` reshapes `comfy.gguf.orig_shape.*` tensors.
- **ClipProj (`0007`):** `ClipProj::ClipProjRunner` (ridge + FP16 residual MLP + sink token) matched exact float reference math on CPU (`max_abs_err = 5.4e-5`) and executed cleanly on Vulkan.
- **ParamTransform (`0004`):** load-time `.scale` `+1` transform with `enable_mmap=true` applied `+1` once and preserved exact `+1` across unregister/reload without mutating the shared mmap buffer.

---

## Not Verified

The following areas were not covered by verification:

### 1. End-to-End Model Inference

No full checkpoint weights (Krea2, MiniMax-H3, Wan, LTX, etc.) were run end-to-end.

### 2. Other Compute Backends

The following backends were not compiled:

- CUDA
- HIP / ROCm
- Metal
- SYCL
- MUSA

### 3. Full ClipProj + Qwen3-VL Pipeline Integration

ClipProj was verified in isolation on synthetic Safetensors/GGUF fixtures on CPU and Vulkan, not inside a full MiniMax-H3 + Qwen3-VL generation run.

---

## Summary

The seven-patch series applies cleanly to upstream commit `4aaf34b9868d73d60405e241e1f448428e38f941` and produces the expected Git tree `ff2fb10b0fcf3d833b11a348ca036e985fb53d9a`.

CPU and Vulkan builds passed for `stable-diffusion`, `sd-cli`, and `sd-server`, `dgl-check-builtins` passed, and isolated tests verified GGUF ComfyUI/int metadata, ClipProj (CPU and Vulkan), `ParamTransform` with mmap reload, and backend-only `sd-server` routes. Full model inference and CUDA, HIP, Metal, SYCL, and MUSA builds remain unverified.
