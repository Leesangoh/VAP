import random
from VLABench.tasks.dm_task import *
from VLABench.tasks.hierarchical_tasks.primitive.base import PressEntityTask
from VLABench.tasks.config_manager import BenchTaskConfigManager
from VLABench.utils.register import register
from VLABench.utils.utils import flatten_list
from VLABench.configs.constant import name2class_xml

@register.add_config_manager("select_leather_bag")
class SelectLeatherBagConfigManager(BenchTaskConfigManager):
    """
    Config manager for leather bag selection task.
    Spawns bags at random positions and selects one to press/select.
    """
    seen_bags = ['bag1', 'bag2', 'bag3']
    unseen_bags = []

    def __init__(self,
                 task_name,
                 num_objects=[3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):
        # Choose a random bag from seen bags
        target_bag = random.choice(self.seen_bags)
        return self.get_task_config(target_bag)

    def get_unseen_task_config(self):
        # Choose a random bag from unseen bags
        target_bag = random.choice(self.unseen_bags) if self.unseen_bags else random.choice(self.seen_bags)
        return self.get_task_config(target_bag)

    def get_instruction(self, **kwargs):
        # Generic instruction
        instruction = ["Please select {personalization_token}"]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_bag):
        # Set target entity
        self.target_entity = target_bag
        self.target_container, self.init_container = None, None

        # Get all bags and select num_object bags to load
        all_bags = self.seen_bags + self.unseen_bags
        if target_bag not in all_bags:
            all_bags.append(target_bag)

        # Select bags to load (including target)
        other_bags = [b for b in all_bags if b != target_bag]
        if len(other_bags) >= self.num_object - 1:
            loaded_bags = random.sample(other_bags, self.num_object - 1) + [target_bag]
        else:
            loaded_bags = other_bags + [target_bag]

        random.shuffle(loaded_bags)

        # Create bag entities
        for i, bag in enumerate(loaded_bags):
            bag_config = self.get_bag_config(bag, position_index=i)
            self.config["task"]["components"].append(bag_config)

        # Set up condition for pressing the target bag
        self.get_condition_config(target_bag)
        self.get_instruction()
        return self.config

    def get_bag_config(self, bag_name, position_index=0):
        # Random position on table
        x_pos = random.uniform(-0.35, 0.35)
        y_pos = random.uniform(-0.5, 0.2)

        bag_config = dict(
            name=bag_name,
            xml_path=name2class_xml.get(bag_name, [None, 'obj/meshes/bags/bag1/collision/leather_bag.xml'])[-1],
            position=[x_pos, y_pos, 0.85],
        )
        bag_config["class"] = "Bag"
        return bag_config

    def get_condition_config(self, target_bag, **kwargs):
        # Condition: press the bag entity directly
        condition_config = dict(
            press_entity=dict(
                target_entity=target_bag,
                robot="robot",
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_task("select_leather_bag")
class SelectLeatherBagTask(PressEntityTask):
    """
    Task for selecting a leather bag.
    NO custom build_from_config to ensure gravity works correctly.
    Bags have high mass for stable interaction.
    """
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def initialize_episode(self, physics, random_state):
        """
        Set high mass for bag entities for stable interaction.
        """
        result = super().initialize_episode(physics, random_state)

        # Set high mass for bag entities
        for key, entity in self.entities.items():
            if key not in ["table"] and "bag" in key.lower():
                entity.set_mass(50.0)

        return result

    def reset_camera_views(self, index=1):
        return super().reset_camera_views(index)
