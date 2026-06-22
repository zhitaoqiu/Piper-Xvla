from pathlib import Path

from piper_xvla.train_plan import (
    XVLATrainPlan,
    build_lerobot_train_command,
    command_to_shell,
    plan_from_json,
    parse_episode_list,
    resolve_dataset_fields,
    with_overrides,
)


def test_resolve_dataset_fields_for_local_path():
    plan = XVLATrainPlan(dataset="data/my_dataset", output_dir="outputs/run")
    repo_id, root = resolve_dataset_fields(plan)
    assert repo_id == "piper/my_dataset"
    assert root == "data/my_dataset"


def test_train_command_contains_xvla_defaults_and_rename_map():
    plan = XVLATrainPlan(dataset="data/my_dataset", output_dir="outputs/run", steps=123, batch_size=2)
    cmd = build_lerobot_train_command(plan)
    shell = command_to_shell(cmd)
    assert "--policy.path=lerobot/xvla-base" in cmd
    assert "--policy.action_mode=auto" in cmd
    assert "--policy.max_action_dim=20" in cmd
    assert "--policy.empty_cameras=1" in cmd
    assert "--steps=123" in cmd
    assert "--batch_size=2" in cmd
    assert "--dataset.root=data/my_dataset" in cmd
    assert "--dataset.image_transforms.enable=false" in cmd
    assert "observation.images.global_rgb" in shell
    assert "observation.images.image2" in shell


def test_image_transforms_can_be_enabled_and_disabled_by_override():
    plan = XVLATrainPlan(dataset="data/my_dataset", output_dir="outputs/run", image_transforms=True)
    assert "--dataset.image_transforms.enable=true" in build_lerobot_train_command(plan)

    noaug_plan = with_overrides(plan, image_transforms=False)
    assert noaug_plan.image_transforms is False
    assert "--dataset.image_transforms.enable=false" in build_lerobot_train_command(noaug_plan)


def test_noaug_config_disables_image_transforms():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "xvla_piper_noaug.json"
    plan = plan_from_json(config_path)
    assert plan.image_transforms is False
    assert "--dataset.image_transforms.enable=false" in build_lerobot_train_command(plan)


def test_dataset_episodes_are_emitted_as_lerobot_list():
    episodes = parse_episode_list("0,2,4,6")
    plan = XVLATrainPlan(
        dataset="data/my_dataset",
        output_dir="outputs/run",
        job_name="episode_subset",
        dataset_episodes=episodes,
    )
    cmd = build_lerobot_train_command(plan)
    assert "--dataset.episodes=[0,2,4,6]" in cmd
    assert "--job_name=episode_subset" in cmd
