import random
from VLABench.tasks.dm_task import *
from VLABench.tasks.hierarchical_tasks.primitive.base import PressEntityTask
from VLABench.tasks.config_manager import BenchTaskConfigManager
from VLABench.utils.register import register
from VLABench.utils.utils import flatten_list
from VLABench.configs.constant import name2class_xml

@register.add_config_manager("select_cup")
class SelectCupConfigManager(BenchTaskConfigManager):
    """
    Config manager for cup selection task.
    Spawns cups at random positions and selects one to press/select.
    """
    seen_cups = ['cup1', 'cup2', 'cup3']
    unseen_cups = []

    def __init__(self,
                 task_name,
                 num_objects=[3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):
        target_cup = random.choice(self.seen_cups)
        return self.get_task_config(target_cup)

    def get_unseen_task_config(self):
        target_cup = random.choice(self.unseen_cups) if self.unseen_cups else random.choice(self.seen_cups)
        return self.get_task_config(target_cup)

    def get_instruction(self, **kwargs):
        instruction = ["Please select {personalization_token}"]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_cup):
        self.target_entity = target_cup
        self.target_container, self.init_container = None, None

        all_cups = self.seen_cups + self.unseen_cups
        if target_cup not in all_cups:
            all_cups.append(target_cup)

        other_cups = [c for c in all_cups if c != target_cup]
        if len(other_cups) >= self.num_object - 1:
            loaded_cups = random.sample(other_cups, self.num_object - 1) + [target_cup]
        else:
            loaded_cups = other_cups + [target_cup]

        random.shuffle(loaded_cups)

        for i, cup in enumerate(loaded_cups):
            cup_config = self.get_cup_config(cup, position_index=i)
            self.config["task"]["components"].append(cup_config)

        self.get_condition_config(target_cup)
        self.get_instruction()
        return self.config

    def get_cup_config(self, cup_name, position_index=0):
        x_pos = random.uniform(-0.35, 0.35)
        y_pos = random.uniform(-0.5, 0.2)

        cup_config = dict(
            name=cup_name,
            xml_path=name2class_xml.get(cup_name, [None, 'obj/meshes/tableware/cup.xml'])[-1],
            position=[x_pos, y_pos, 0.85],
        )
        cup_config["class"] = "TableWare"
        return cup_config

    def get_condition_config(self, target_cup, **kwargs):
        condition_config = dict(
            press_entity=dict(
                target_entity=target_cup,
                robot="robot",
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_task("select_cup")
class SelectCupTask(PressEntityTask):
    """
    Task for selecting a cup.
    NO custom build_from_config to ensure gravity works correctly.
    """
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def initialize_episode(self, physics, random_state):
        result = super().initialize_episode(physics, random_state)

        for key, entity in self.entities.items():
            if key not in ["table"] and "cup" in key.lower():
                entity.set_mass(50.0)

        return result

    def reset_camera_views(self, index=1):
        return super().reset_camera_views(index)
