import random
from VLABench.tasks.dm_task import *
from VLABench.tasks.hierarchical_tasks.primitive.base import PressEntityTask
from VLABench.tasks.config_manager import BenchTaskConfigManager
from VLABench.utils.register import register
from VLABench.utils.utils import flatten_list
from VLABench.configs.constant import name2class_xml

@register.add_config_manager("select_cat_figurine")
class SelectCatFigurineConfigManager(BenchTaskConfigManager):
    """
    Config manager for cat figurine selection task.
    Spawns cat figurines at random positions and selects one to press/select.
    """
    seen_cats = ['cat1', 'cat2', 'cat3']
    unseen_cats = []

    def __init__(self,
                 task_name,
                 num_objects=[3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):
        target_cat = random.choice(self.seen_cats)
        return self.get_task_config(target_cat)

    def get_unseen_task_config(self):
        target_cat = random.choice(self.unseen_cats) if self.unseen_cats else random.choice(self.seen_cats)
        return self.get_task_config(target_cat)

    def get_instruction(self, **kwargs):
        instruction = ["Please select {personalization_token}"]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_cat):
        self.target_entity = target_cat
        self.target_container, self.init_container = None, None

        all_cats = self.seen_cats + self.unseen_cats
        if target_cat not in all_cats:
            all_cats.append(target_cat)

        other_cats = [c for c in all_cats if c != target_cat]
        if len(other_cats) >= self.num_object - 1:
            loaded_cats = random.sample(other_cats, self.num_object - 1) + [target_cat]
        else:
            loaded_cats = other_cats + [target_cat]

        random.shuffle(loaded_cats)

        for i, cat in enumerate(loaded_cats):
            cat_config = self.get_cat_config(cat, position_index=i)
            self.config["task"]["components"].append(cat_config)

        self.get_condition_config(target_cat)
        self.get_instruction()
        return self.config

    def get_cat_config(self, cat_name, position_index=0):
        x_pos = random.uniform(-0.35, 0.35)
        y_pos = random.uniform(-0.5, 0.2)

        cat_config = dict(
            name=cat_name,
            xml_path=name2class_xml.get(cat_name, [None, 'obj/meshes/figurines/cat.xml'])[-1],
            position=[x_pos, y_pos, 0.85],
        )
        cat_config["class"] = "Figurine"
        return cat_config

    def get_condition_config(self, target_cat, **kwargs):
        condition_config = dict(
            press_entity=dict(
                target_entity=target_cat,
                robot="robot",
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_task("select_cat_figurine")
class SelectCatFigurineTask(PressEntityTask):
    """
    Task for selecting a cat figurine.
    NO custom build_from_config to ensure gravity works correctly.
    """
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def initialize_episode(self, physics, random_state):
        result = super().initialize_episode(physics, random_state)

        for key, entity in self.entities.items():
            if key not in ["table"] and "cat" in key.lower():
                entity.set_mass(50.0)

        return result

    def reset_camera_views(self, index=1):
        return super().reset_camera_views(index)
