import random
from VLABench.tasks.dm_task import *
from VLABench.tasks.hierarchical_tasks.primitive.base import PressEntityTask
from VLABench.tasks.config_manager import BenchTaskConfigManager
from VLABench.utils.register import register
from VLABench.utils.utils import flatten_list
from VLABench.configs.constant import name2class_xml

@register.add_config_manager("select_miniature_house")
class SelectMiniatureHouseConfigManager(BenchTaskConfigManager):
    """
    Config manager for miniature house selection task.
    Spawns miniature houses at random positions and selects one to press/select.
    """
    seen_houses = ['house1', 'house2', 'house3']
    unseen_houses = []

    def __init__(self,
                 task_name,
                 num_objects=[3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):
        target_house = random.choice(self.seen_houses)
        return self.get_task_config(target_house)

    def get_unseen_task_config(self):
        target_house = random.choice(self.unseen_houses) if self.unseen_houses else random.choice(self.seen_houses)
        return self.get_task_config(target_house)

    def get_instruction(self, **kwargs):
        instruction = ["Please select {personalization_token}"]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_house):
        self.target_entity = target_house
        self.target_container, self.init_container = None, None

        all_houses = self.seen_houses + self.unseen_houses
        if target_house not in all_houses:
            all_houses.append(target_house)

        other_houses = [h for h in all_houses if h != target_house]
        if len(other_houses) >= self.num_object - 1:
            loaded_houses = random.sample(other_houses, self.num_object - 1) + [target_house]
        else:
            loaded_houses = other_houses + [target_house]

        random.shuffle(loaded_houses)

        for i, house in enumerate(loaded_houses):
            house_config = self.get_house_config(house, position_index=i)
            self.config["task"]["components"].append(house_config)

        self.get_condition_config(target_house)
        self.get_instruction()
        return self.config

    def get_house_config(self, house_name, position_index=0):
        x_pos = random.uniform(-0.35, 0.35)
        y_pos = random.uniform(-0.5, 0.2)

        house_config = dict(
            name=house_name,
            xml_path=name2class_xml.get(house_name, [None, 'obj/meshes/miniatures/house.xml'])[-1],
            position=[x_pos, y_pos, 0.85],
        )
        house_config["class"] = "Miniature"
        return house_config

    def get_condition_config(self, target_house, **kwargs):
        condition_config = dict(
            press_entity=dict(
                target_entity=target_house,
                robot="robot",
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_task("select_miniature_house")
class SelectMiniatureHouseTask(PressEntityTask):
    """
    Task for selecting a miniature house.
    NO custom build_from_config to ensure gravity works correctly.
    """
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def initialize_episode(self, physics, random_state):
        result = super().initialize_episode(physics, random_state)

        for key, entity in self.entities.items():
            if key not in ["table"] and "house" in key.lower():
                entity.set_mass(50.0)

        return result

    def reset_camera_views(self, index=1):
        return super().reset_camera_views(index)
