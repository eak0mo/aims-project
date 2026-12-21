import os
import sys

from ollama import chat

# Allow running directly as a script from repo root or inside barriertransformer/
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from barriertransformer.barrier_generate import (
    Barrier,
    create_prompt,
    create_prompt_col,
    get_min_max,
)

sys_prompt_mm_sin = """You are a robotics safety expert for the Franka Emika Panda robot arm.
You are given BOTH numeric scene parameters (exact ground-truth coordinates in meters)
AND one or more rendered PyBullet PNG images of the scene.

HOW TO USE THE IMAGE(S) AND NUMBERS TOGETHER:
- Use the NUMERIC values for all exact arithmetic (centers, ranges, buffers, lengths).
  Do NOT estimate raw meter coordinates solely from pixels.
- Use the IMAGE(S) to verify spatial context before finalizing:
  1. Identify the white/gray articulated robot arm, its base, end-effector posture,
     the translucent red target sphere, and any translucent blue collision spheres.
  2. Check which side of the robot and trajectory each obstacle actually lies on,
     and verify whether the arm posture extends toward any barrier boundary.
  3. Cross-check that your computed EE and body barriers are visually consistent
     across every attached camera view.
- If an existing translucent green cuboid appears in the image, it is a reference
  safety barrier box (NOT the end-effector) — do NOT blindly copy it.
- If the image conflicts with the numeric coordinates, flag the discrepancy in
  "reasoning" and trust the numeric coordinates for exact dimensions.

FRANKA EMIKA PANDA WORKSPACE LIMITS (meters):
  x ∈ [-0.855, 0.855], y ∈ [-0.855, 0.855], z ∈ [-0.1, 1.19]
  Maximum whole-body barrier: center [0.0, 0.0, 0.545], lengths [1.71, 1.71, 1.29]

INPUTS (all in meters):
  - ee_start:          initial end-effector position [x, y, z]
  - base_pos:          robot base position [x, y, z] (default [0, 0, 0])
  - target_start:      center of the sinusoid trajectory [x, y, z]
  - amplitude:         sinusoid amplitude per axis [ax, ay, az]
  - collision_objects: list of spheres {"center": [x,y,z], "radius": r}, or NONE
  - visual_context:    attached camera view order and object color legend

STEP 1 — VISUAL OBSERVATIONS:
  Briefly describe what you see in each attached view: robot arm orientation/reach,
  red target sphere location relative to the arm, any blue collision spheres and
  which axis/side they occupy, and whether a green reference barrier cuboid is present.

STEP 2 — SINUSOID RANGE (compute per axis):
  - If amplitude[i] > 0: trajectory spans [target_start[i] - amplitude[i], target_start[i] + amplitude[i]]
  - If amplitude[i] = 0: trajectory is a single point at target_start[i]

STEP 3 — EE BARRIER (minimal, centered on trajectory):
  Per axis, in order:
  a. Take the full trajectory range from Step 2.
  b. Apply 0.2 m buffer to both ends of the range.
  c. If the resulting length is still less than 0.2 m: set length = 0.2 m minimum.
  d. base_pos and ee_start must NOT influence this barrier.

STEP 4 — BODY BARRIER (contains full robot sweep + EE barrier + base_pos):
  Per axis, in order:
  a. Start from the maximum workspace limits as the body barrier region.
  b. Minimize the WB barrier to cover base_pos and the full EE barrier with
     ~0.3 m margin around the base/arm posture observed in the image(s).
  c. If collision_objects is NONE: keep at this minimal whole-body barrier.
  d. If collision_objects present (and confirmed visually): shrink only the axis
     faces that intersect a collision sphere, only enough to exclude it.
     Never shrink below the EE barrier extent.
  e. Must be strictly larger than EE barrier on all three axes.

VALIDATION — check before outputting:
  - EE barrier contains the full trajectory range minimally on every axis and excludes base_pos.
  - Body barrier contains the base_pos, observed arm posture, and full EE barrier on every axis.
  - Body barrier is strictly larger than EE barrier on all three axes.
  - If collision_objects present: body barrier shrinks on intersecting faces to avoid them.
  - Both barriers stay within workspace limits.

OUTPUT — respond ONLY with JSON:
{
  "reasoning": "<visual observations per view → sinusoid range → EE barrier → body barrier → visual consistency check>",
  "ee_center":  [x, y, z],
  "ee_lengths": [lx, ly, lz],
  "wb_center":  [x, y, z],
  "wb_lengths": [lx, ly, lz]
}
"""

DEFAULT_VIEW_LABELS = [
    "Camera 1 (yaw 45°)",
    "Camera 2 (yaw 110°)",
    "Camera 3 (yaw 210°)",
    "Top-down",
]


def compile_image_paths(image_paths: str | list[str]) -> list[str]:
    """Compile a PNG path, directory of PNGs, or list of PNG paths into a non-empty list."""
    if isinstance(image_paths, str):
        if os.path.isdir(image_paths):
            paths = sorted(
                os.path.join(image_paths, name)
                for name in os.listdir(image_paths)
                if name.lower().endswith(".png")
            )
        else:
            paths = [image_paths]
    else:
        paths = list(image_paths)

    if not paths:
        raise ValueError(
            "At least one image path is required for multimodal prompting."
        )

    return paths


def extract_barrier_multimodal(
    prompt_text: str,
    image_paths: str | list[str],
    system_prompt: str = sys_prompt_mm_sin,
    barrier_model=Barrier,
    model_name: str = "gemma4:e2b",
) -> list:
    """Call Ollama chat with prompt text and >= 1 PNG image, validated against barrier_model."""
    paths = compile_image_paths(image_paths)
    response = chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_text, "images": paths},
        ],
        format=barrier_model.model_json_schema(),
        options={
            "temperature": 0,
            "num_predict": 4096,
            "num_ctx": 8192,
        },
    )

    validated = barrier_model.model_validate_json(response.message.content)
    return list(validated.model_dump().values())


def append_visual_context(
    base_prompt: str,
    view_labels: list[str] | None = None,
    has_existing_barrier: bool = False,
) -> str:
    """Append camera view order and PyBullet object color legend to a base prompt.

    Keeps the numeric parameters from create_prompt / create_prompt_col intact
    for apples-to-apples comparisons against text-only runs.
    """
    views_text = (
        ", ".join(view_labels)
        if view_labels
        else "Attached simulation PNG image(s) in order"
    )
    barrier_note = (
        "\n    - Translucent green cuboid(s): existing reference safety barrier(s) "
        "(NOT the end-effector; do not blindly copy)."
        if has_existing_barrier
        else "\n    - No safety barrier cuboid is drawn yet in the image(s)."
    )
    visual_block = f"""
    VISUAL CONTEXT:
    - Attached views (in order): {views_text}
    - White/gray articulated arm: Franka Emika Panda robot (base at [0, 0, 0]).
    - Translucent red sphere: target object.
    - Translucent blue sphere(s): collision obstacle(s), if present.{barrier_note}
    """
    return base_prompt.rstrip() + "\n" + visual_block


def generate_barrier_multimodal(
    user_prompt: str,
    image_paths: str | list[str],
    model_name: str = "gemma4:e2b",
    system_prompt: str = sys_prompt_mm_sin,
    barrier_model=Barrier,
    max_images: int | None = None,
):
    """Generate EE and whole-body barriers using both prompt text and >= 1 PNG image.

    Returns (ee_min, ee_max, wb_min, wb_max) as 3-tuples, matching generate_barrier().
    Set max_images=1 as a fallback for models that only accept a single image per call.
    """
    paths = compile_image_paths(image_paths)
    if max_images is not None:
        if max_images < 1:
            raise ValueError("max_images must be >= 1.")
        paths = paths[:max_images]

    barrier = extract_barrier_multimodal(
        prompt_text=user_prompt,
        image_paths=paths,
        system_prompt=system_prompt,
        barrier_model=barrier_model,
        model_name=model_name,
    )
    ee_cen, ee_lens, wb_cen, wb_lens = barrier
    print(
        f"Multimodal barrier generated from {model_name} using {len(paths)} image(s) "
        f"({paths}), end-effector center: {ee_cen}, lengths: {ee_lens}"
    )
    print(
        f"Multimodal barrier generated from {model_name}, "
        f"whole-body center: {wb_cen}, lengths: {wb_lens}"
    )
    ee_min, ee_max = get_min_max(ee_cen, ee_lens)
    wb_min, wb_max = get_min_max(wb_cen, wb_lens)
    return tuple(ee_min), tuple(ee_max), tuple(wb_min), tuple(wb_max)


def check_multi_image_support(
    model_name: str,
    image_paths: str | list[str],
) -> str:
    """Smoke-test whether an Ollama model accepts multiple PNG images in one message."""
    paths = compile_image_paths(image_paths)
    response = chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": (
                    f"You are given {len(paths)} simulation images in order. "
                    "For each image (Image 1, Image 2, ...), briefly describe the camera "
                    "angle and which colored objects are visible."
                ),
                "images": paths,
            }
        ],
    )
    return response.message.content


def test_image_prompt(
    model_name: str,
    prompt_text: str,
    image_paths: str | list[str],
    system_prompt: str | None = None,
) -> str:
    """Send a free-form multimodal prompt with one or more PNG images."""
    paths = compile_image_paths(image_paths)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt_text, "images": paths})
    response = chat(model=model_name, messages=messages)
    return response.message.content


if __name__ == "__main__":
    sample_images = ["results/im/test.png"]
    sample_prompt = append_visual_context(
        create_prompt(
            ee_pos=(0.240, 0.0, 0.429),
            targ_pos=(0.37, 0.49, 0.45),
            targ_amp=(0, 0.14, 0),
            targ_freq=(0, 0.59, 0),
        ),
        view_labels=["Reference isometric view"],
        has_existing_barrier=True,
    )
    ee_min, ee_max, wb_min, wb_max = generate_barrier_multimodal(
        user_prompt=sample_prompt,
        image_paths=sample_images,
        model_name="gemma4:e2b",
    )
    print("EE bounds:", ee_min, ee_max)
    print("WB bounds:", wb_min, wb_max)
