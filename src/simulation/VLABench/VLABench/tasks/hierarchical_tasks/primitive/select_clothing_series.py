import random
from VLABench.tasks.dm_task import *
from VLABench.tasks.hierarchical_tasks.primitive.base import PressEntityTask
from VLABench.tasks.config_manager import BenchTaskConfigManager
from VLABench.utils.register import register
from VLABench.utils.utils import flatten_list
from VLABench.configs.constant import name2class_xml

@register.add_config_manager("select_shoe")
class SelectShoeConfigManager(BenchTaskConfigManager):
    """
    Config manager for shoe selection task.
    Spawns shoes at random positions and selects one to press/select.
    """
    seen_shoes = ['shoe1', 'shoe2', 'shoe3']
    unseen_shoes = []

    def __init__(self,
                 task_name,
                 num_objects=[3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):
        target_shoe = random.choice(self.seen_shoes)
        return self.get_task_config(target_shoe)

    def get_unseen_task_config(self):
        target_shoe = random.choice(self.unseen_shoes) if self.unseen_shoes else random.choice(self.seen_shoes)
        return self.get_task_config(target_shoe)

    def get_instruction(self, **kwargs):
        instruction = ["Please select {personalization_token}"]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_shoe):
        self.target_entity = target_shoe
        self.target_container, self.init_container = None, None

        all_shoes = self.seen_shoes + self.unseen_shoes
        if target_shoe not in all_shoes:
            all_shoes.append(target_shoe)

        other_shoes = [s for s in all_shoes if s != target_shoe]
        if len(other_shoes) >= self.num_object - 1:
            loaded_shoes = random.sample(other_shoes, self.num_object - 1) + [target_shoe]
        else:
            loaded_shoes = other_shoes + [target_shoe]

        random.shuffle(loaded_shoes)

        for i, shoe in enumerate(loaded_shoes):
            shoe_config = self.get_shoe_config(shoe, position_index=i)
            self.config["task"]["components"].append(shoe_config)

        self.get_condition_config(target_shoe)
        self.get_instruction()
        return self.config

    def get_shoe_config(self, shoe_name, position_index=0):
        x_pos = random.uniform(-0.35, 0.35)
        y_pos = random.uniform(-0.5, 0.2)

        shoe_config = dict(
            name=shoe_name,
            xml_path=name2class_xml.get(shoe_name, [None, 'obj/meshes/shoes/shoe.xml'])[-1],
            position=[x_pos, y_pos, 0.85],
        )
        shoe_config["class"] = "Clothing"
        return shoe_config

    def get_condition_config(self, target_shoe, **kwargs):
        condition_config = dict(
            press_entity=dict(
                target_entity=target_shoe,
                robot="robot",
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_task("select_shoe")
class SelectShoeTask(PressEntityTask):
    """
    Task for selecting a shoe.
    NO custom build_from_config to ensure gravity works correctly.
    """
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def initialize_episode(self, physics, random_state):
        result = super().initialize_episode(physics, random_state)

        for key, entity in self.entities.items():
            if key not in ["table"] and "shoe" in key.lower():
                entity.set_mass(50.0)

        return result

    def reset_camera_views(self, index=1):
        return super().reset_camera_views(index)