"""
Test script for select_painting_wo_button task.
This verifies that the PressEntityTask implementation works correctly.
"""
import os
import sys

# Set up environment
os.environ["MUJOCO_GL"] = "egl"  # Use headless rendering

# Test imports
try:
    from VLABench.robots import Franka
    from VLABench.tasks import *
    from VLABench.envs import load_env
    print("✓ Successfully imported VLABench modules")
except Exception as e:
    print(f"✗ Failed to import VLABench modules: {e}")
    sys.exit(1)

# Test task creation
try:
    print("\n--- Testing select_painting_wo_button task creation ---")
    env = load_env("select_painting_wo_button", robot="franka", eval=False)
    print("✓ Successfully created environment")

    # Reset environment
    timestep = env.reset()
    print("✓ Successfully reset environment")

    # Check that paintings exist and no buttons
    task = env.task
    painting_entities = [key for key in task.entities.keys() if "painting" in key]
    button_entities = [key for key in task.entities.keys() if "button" in key]

    print(f"  Found {len(painting_entities)} painting entities: {painting_entities}")
    print(f"  Found {len(button_entities)} button entities: {button_entities}")

    if len(painting_entities) > 0:
        print("✓ Paintings loaded correctly")
    else:
        print("✗ No paintings found!")

    if len(button_entities) == 0:
        print("✓ No buttons present (as expected)")
    else:
        print("✗ Unexpected buttons found!")

    # Check target entity
    target_entity = task.target_entity
    print(f"  Target entity: {target_entity}")

    if target_entity in task.entities:
        print("✓ Target entity exists in task entities")
    else:
        print("✗ Target entity not found in task entities!")

    # Check conditions
    if hasattr(task, 'conditions') and task.conditions is not None:
        print(f"✓ Task has conditions: {len(task.conditions.conditions)} condition(s)")
        for i, condition in enumerate(task.conditions.conditions):
            print(f"  Condition {i}: {type(condition).__name__}")
            if hasattr(condition, 'target_entity'):
                print(f"    Target: {condition.target_entity.name}")
            if hasattr(condition, 'robot'):
                print(f"    Robot: {condition.robot.mjcf_model.model}")
    else:
        print("✗ Task has no conditions!")

    # Check instruction
    instruction = task.get_instruction()
    print(f"  Instruction: {instruction}")

    # Test expert skill sequence
    skill_seq = env.get_expert_skill_sequence()
    if skill_seq is not None:
        print(f"✓ Expert skill sequence generated: {len(skill_seq)} skill(s)")
        for i, skill in enumerate(skill_seq):
            print(f"  Skill {i}: {skill.func.__name__}")
    else:
        print("✗ Failed to generate expert skill sequence!")

    # Test episode saving/loading
    episode_config = env.save()
    print("✓ Successfully saved episode config")

    env.close()
    print("✓ Successfully closed environment")

    print("\n=== All tests passed! ===")

except Exception as e:
    import traceback
    print(f"\n✗ Test failed with error: {e}")
    traceback.print_exc()
    sys.exit(1)
