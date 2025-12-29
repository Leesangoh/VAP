import random
import os
import json
import numpy as np
from VLABench.tasks.dm_task import *
from VLABench.tasks.hierarchical_tasks.primitive.base import PressButtonTask, PrimitiveTask, PressEntityTask
from VLABench.tasks.config_manager import BenchTaskConfigManager, PressButtonConfigManager
from VLABench.utils.register import register
from VLABench.utils.utils import flatten_list, euler_to_quaternion
from VLABench.tasks.components import Button, RandomGeom
from VLABench.configs.constant import name2class_xml

@register.add_config_manager("select_painting")
class SelectPaintingConfigManager(PressButtonConfigManager):
    seen_style = ['Romanticism', 'Realism', 'Rococo', 'Baroque', 'Symbolism', 'Minimalism', 'Post-Impressionism', 'Surrealism', 'Ukiyo-e']
    unseen_style = ['Academicism', 'Expressionism', 'Impressionism', 'Neoclassicism', 'Art Nouveau', 'Cubism']
    def __init__(self, 
                 task_name,
                 num_objects = [3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)
    
    def get_seen_task_config(self):  # to choose target style and all loaded styles
        target_style = random.choice(self.seen_style)
        if isinstance(target_style, list):  # multitple forms in one style
            target_style = random.choice(target_style)
        return self.get_task_config(target_style)
    
    def get_unseen_task_config(self):  # to choose target style and all loaded styles
        target_style = random.choice(self.unseen_style)
        if isinstance(target_style, list):  # multitple forms in one style
            target_style = random.choice(target_style)
        return self.get_task_config(target_style)
    
    def get_instruction(self, target_style, **kwargs):
        instruction = [f"Please select the painting of style {target_style.lower()}."]
        self.config["task"]["instructions"] = instruction
        return self.config
    
    def get_task_config(self, target_style):
        self.load_buttons()
        self.target_entity, self.target_container, self.init_container = target_style, None, None
        other_styles = flatten_list(self.seen_style) + flatten_list(self.unseen_style)
        other_styles.remove(target_style)
        loaded_styles = random.sample(other_styles, self.num_object-1) + [target_style]
        random.shuffle(loaded_styles)
        buttons_config = [config for config in self.config["task"]["components"] if config["class"] == Button]
        for style, button_config in zip(loaded_styles, buttons_config):
            style_config = self.get_style_config(style)
            button_config["subentities"] = [style_config]
            if style == target_style:
                self.get_condition_config(button_config["name"])
        self.get_instruction(target_style)
        return self.config
        
    def get_style_config(self, style):
        style_painting_config = dict(
            name=f"{style.lower()}_painting",
            style=style,
            xml_path=name2class_xml["painting"][-1],
            position=[random.uniform(-0.05, 0.05), random.uniform(0.05, 0.1), 0.0],
        )
        style_painting_config["class"] = name2class_xml["painting"][0]
        return style_painting_config


@register.add_config_manager("select_painting_wo_button")
class SelectPaintingWoButtonConfigManager(BenchTaskConfigManager):
    seen_style = ['Romanticism', 'Realism', 'Rococo', 'Baroque', 'Symbolism', 'Minimalism', 'Post-Impressionism', 'Surrealism', 'Ukiyo-e']
    unseen_style = ['Academicism', 'Expressionism', 'Impressionism', 'Neoclassicism', 'Art Nouveau', 'Cubism']
    def __init__(self,
                 task_name,
                 num_objects = [3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):  # to choose target style and all loaded styles
        target_style = random.choice(self.seen_style)
        if isinstance(target_style, list):  # multitple forms in one style
            target_style = random.choice(target_style)
        return self.get_task_config(target_style)

    def get_unseen_task_config(self):  # to choose target style and all loaded styles
        target_style = random.choice(self.unseen_style)
        if isinstance(target_style, list):  # multitple forms in one style
            target_style = random.choice(target_style)
        return self.get_task_config(target_style)

    def get_instruction(self, target_style, **kwargs):
        instruction = [f"Please select the painting of style {target_style.lower()}."]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_style):
        # Load paintings directly without buttons
        self.target_entity = f"{target_style.lower()}_painting"
        self.target_container, self.init_container = None, None
        other_styles = flatten_list(self.seen_style) + flatten_list(self.unseen_style)
        other_styles.remove(target_style)
        loaded_styles = random.sample(other_styles, self.num_object-1) + [target_style]
        random.shuffle(loaded_styles)

        # Create painting entities directly on the table
        for i, style in enumerate(loaded_styles):
            style_config = self.get_style_config(style, position_index=i)
            self.config["task"]["components"].append(style_config)

        # Set up condition for pressing the target painting entity
        self.get_condition_config(target_style)
        self.get_instruction(target_style)
        return self.config

    def get_style_config(self, style, position_index=0):
        # Position paintings in a row on the table
        x_offset = (position_index - 1) * 0.35  # spacing between paintings
        style_painting_config = dict(
            name=f"{style.lower()}_painting",
            style=style,
            xml_path=name2class_xml["painting"][-1],
            position=[x_offset + random.uniform(-0.05, 0.05),
                     random.uniform(-0.1, 0.0),
                     0.80],  # placed on table surface
        )
        style_painting_config["class"] = name2class_xml["painting"][0]
        return style_painting_config

    def get_condition_config(self, target_style, **kwargs):
        # Condition: press the target painting entity
        # The robot parameter will be automatically filled by init_conditions in dm_task.py
        condition_config = dict(
            press_entity=dict(
                target_entity=f"{target_style.lower()}_painting",
                robot="robot",  # This will be replaced with actual robot object
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_config_manager("select_single_painting_wo_button")
class SelectSinglePaintingWoButtonConfigManager(BenchTaskConfigManager):
    """
    A single painting selection task that spawns only ONE painting at a random position.
    The painting style is random and the instruction is generic "Select the painting".
    Uses the same robot configuration as select_painting_wo_button.
    """
    seen_style = ['Romanticism', 'Realism', 'Rococo', 'Baroque', 'Symbolism', 'Minimalism', 'Post-Impressionism', 'Surrealism', 'Ukiyo-e']
    unseen_style = ['Academicism', 'Expressionism', 'Impressionism', 'Neoclassicism', 'Art Nouveau', 'Cubism']

    def __init__(self,
                 task_name,
                 num_objects=[1],  # Only 1 painting
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):
        # Choose a random painting style from seen styles
        target_style = random.choice(flatten_list(self.seen_style))
        return self.get_task_config(target_style)

    def get_unseen_task_config(self):
        # Choose a random painting style from unseen styles
        target_style = random.choice(flatten_list(self.unseen_style))
        return self.get_task_config(target_style)

    def get_instruction(self, **kwargs):
        # Generic instruction without mentioning style
        instruction = ["select the painting."]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_style):
        # Load only one painting at a random position
        self.target_entity = f"{target_style.lower()}_painting"
        self.target_container, self.init_container = None, None

        # Create single painting entity at random position on the table
        painting_config = self.get_single_painting_config(target_style)
        self.config["task"]["components"].append(painting_config)

        # Set up condition for pressing the painting
        self.get_condition_config(target_style)
        self.get_instruction()
        return self.config

    def get_single_painting_config(self, style):
        """
        Generate painting config at random position.
        X and Y positions are both randomly sampled.
        """
        # Random x position across full range
        x_pos = random.uniform(-0.35, 0.35)
        # Random y position (always random for natural distribution)
        y_pos = random.uniform(-0.5, 0.2)

        painting_config = dict(
            name=f"{style.lower()}_painting",
            style=style,
            xml_path=name2class_xml["painting"][-1],
            position=[x_pos, y_pos, 0.85],  # Random position on table surface
        )
        painting_config["class"] = name2class_xml["painting"][0]
        return painting_config

    def get_condition_config(self, target_style, **kwargs):
        # Condition: press the painting
        condition_config = dict(
            press_entity=dict(
                target_entity=f"{target_style.lower()}_painting",
                robot="robot",
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_config_manager("select_mixed")
class SelectMixedConfigManager(BenchTaskConfigManager):
    """
    A mixed selection task that places different types of objects (fruit, book, drink, toy) on the table.
    The robot needs to select the object by category type, which is more generic and easier for VLA to learn.
    Uses the same robot configuration as select_painting_wo_button.
    """
    # Define object categories with representative objects
    object_categories = {
        'fruit': ['apple', 'banana', 'orange', 'pear', 'strawberry', 'kiwi', 'mango'],
        'book': ['python', 'opengl', 'steve_jobs', 'educated', 'cybersecurity'],
        'drink': ['cola', 'spirit', 'monster', 'redbull', 'juice', 'milk'],
        'toy': ['mickey', 'batman', 'spiderman', 'hulk', 'luffy', 'woody'],
    }

    def __init__(self,
                 task_name,
                 num_objects=[3],
                 **kwargs):
        super().__init__(task_name, num_objects, **kwargs)

    def get_seen_task_config(self):
        # Choose a random target category
        target_category = random.choice(list(self.object_categories.keys()))
        return self.get_task_config(target_category)

    def get_unseen_task_config(self):
        # For unseen, still use same categories but different object instances
        target_category = random.choice(list(self.object_categories.keys()))
        return self.get_task_config(target_category)

    def get_instruction(self, target_category, **kwargs):
        # Use category name for better generalization, remove "Please"
        instruction = [f"select the {target_category}."]
        self.config["task"]["instructions"] = instruction
        return self.config

    def get_task_config(self, target_category):
        # Load objects directly without buttons
        self.target_category = target_category

        # Select one object from each of 3 different categories, including the target
        available_categories = list(self.object_categories.keys())

        # Ensure we have the target category
        selected_categories = [target_category]
        available_categories.remove(target_category)

        # Add 2 more random categories
        selected_categories.extend(random.sample(available_categories, min(2, self.num_object - 1)))
        random.shuffle(selected_categories)

        # Create object entities directly on the table
        for i, category in enumerate(selected_categories):
            # Pick a random object from this category
            obj_name = random.choice(self.object_categories[category])
            obj_config = self.get_object_config(obj_name, category, position_index=i)
            self.config["task"]["components"].append(obj_config)

            # Set target entity for the target category
            if category == target_category:
                self.target_entity = obj_config["name"]

        # Set up condition for pressing the target entity
        self.get_condition_config(self.target_entity)
        self.get_instruction(target_category)  # Use category name for generalization
        self.target_container, self.init_container = None, None
        return self.config

    def get_object_config(self, obj_name, category, position_index=0):
        # Position objects in a row on the table (similar to select_painting_wo_button)
        x_offset = (position_index - 1) * 0.25  # spacing between objects (reduced from 0.35 to 0.25 for better reachability)

        obj_config = dict(
            name=f"{obj_name}_{category}",
            xml_path=name2class_xml[obj_name][-1] if isinstance(name2class_xml[obj_name][-1], str) else random.choice(name2class_xml[obj_name][-1]),
            position=[x_offset + random.uniform(-0.03, 0.03),
                     random.uniform(-0.05, 0.05),  # Moved closer to robot (was -0.1 to 0.0, now -0.05 to 0.05)
                     0.85],  # Place on table surface (same height as select_painting_wo_button)
            randomness=dict(
                scale=np.array([2.0, 2.0, 2.0])  # Scale objects by 2x for better trajectory generation
            )
        )

        # Add orientation to make books and drinks lie flat/horizontal for easier robot manipulation
        if category == 'book':
            obj_config["orientation"] = [np.pi/2, 0, 0]  # Book lies flat with cover visible
        elif category == 'drink':
            obj_config["orientation"] = [np.pi/2, 0, 0]  # Drink on its side
        # fruit and toy use default upright orientation [0, 0, 0]

        obj_config["class"] = name2class_xml[obj_name][0]
        return obj_config

    def get_condition_config(self, target_entity, **kwargs):
        # Condition: press the target entity
        condition_config = dict(
            press_entity=dict(
                target_entity=target_entity,
                robot="robot",  # This will be replaced with actual robot object
            )
        )
        self.config["task"]["conditions"] = condition_config

@register.add_config_manager("put_box_on_painting")
class PutBoxOnPaintingConfigManager(BenchTaskConfigManager):
    def __init__(self, 
                 task_name, 
                 num_objects=3, 
                 **kwargs):
        with open(os.path.join(os.getenv("VLABENCH_ROOT"), "configs/task_related/painting.json"), "r") as f:
            paintings = json.load(f)
        super().__init__(task_name, num_objects, seen_object=paintings[::2], unseen_object=paintings[1::2], **kwargs)

    def get_instruction(self, target_entity, **kwargs):
        instruction = [f"Please put the box on the {target_entity}."]
        self.config["task"]["instructions"] = instruction

    def get_condition_config(self, target_entity, **kwargs):
        condition_config = dict(
            contain=dict(
                entities=["target_box"],
                container=target_entity,
            )
        )
        self.config["task"]["conditions"] = condition_config
    
    def get_task_config(self, target_entity, **kwargs):
        self.target_container, self.init_container = target_entity, None
        self.load_objects(target_entity)
        self.get_condition_config(target_entity)
        self.get_instruction(target_entity)
        return self.config
    
    def load_objects(self, target_entity, **kwargs):
        paintings = []
        paintings.append(target_entity)
        other_paintings = flatten_list(self.seen_object) + flatten_list(self.unseen_object)
        other_paintings.remove(target_entity)
        paintings.extend(random.sample(other_paintings, self.num_object-1))
        random.shuffle(paintings)
        for i, painting in enumerate(paintings):
            painting_config = dict(
                name=painting,
                specific_painting=painting,
                xml_path=name2class_xml["painting"][-1],
                position=[random.uniform(-0.05, 0.05) + (i-1) * 0.35, 
                          random.uniform(0., 0.2), 0.8],
            )
            painting_config["class"] = name2class_xml["painting"][0]
            self.config["task"]["components"].append(painting_config)
        
        # load target box
        box_config = dict(
            name="target_box",
            geom_type="box",
            position=[random.uniform(-0.3, 0.3), random.uniform(-0.1, 0), 0.8]
        )
        box_config["class"] = RandomGeom
        self.config["task"]["components"].append(box_config)
        self.target_entity = "target_box"

@register.add_config_manager("hang_picture_on_specific_nail")
class HangPictureConfigManager(BenchTaskConfigManager):
    def __init__(self, 
                 task_name,
                 num_objects = [2],
                 **kwargs):
        with open(os.path.join(os.getenv("VLABENCH_ROOT"), "configs/task_related/painting.json"), "r") as f:
            paintings = json.load(f)
        super().__init__(task_name, num_objects, seen_object=paintings[::2], unseen_object=paintings[1::2], **kwargs)
    
    def load_objects(self, target_entity):
        paintings = []
        paintings.append(target_entity)
        other_paintings = flatten_list(self.seen_object) + flatten_list(self.unseen_object)
        other_paintings.remove(target_entity)
        paintings.extend(random.sample(other_paintings, self.num_object-1))
        random.shuffle(paintings)
        for i, painting in enumerate(paintings):
            painting_config = dict(
                name=f"{painting.lower()}_painting",
                specific_painting=painting, 
                xml_path=name2class_xml["painting"][-1],
                position=[random.uniform(-0.05, 0.05) + (i-0.5) * 0.35, 
                          random.uniform(-0.3, -0.29), 0.8],
            )
            painting_config["class"] = name2class_xml["painting"][0]
            self.config["task"]["components"].append(painting_config)
        
        candidate_z = [1.2 + random.uniform(0, 0.02), 
                       1.3 + random.uniform(-0.02, 0.02), 
                       1.4 + random.uniform(-0.02, 0.02)]
        random.shuffle(candidate_z)
        ordered_z = sorted(candidate_z.copy())
        candidate_positions = [[-0.2+random.uniform(-0.05, 0.05) + 0.2*i, 
                                0.36, z] for i, z in enumerate(candidate_z)]
        target_index = random.randint(0, 2)
        
        self.x_order = target_index
        self.z_order = ordered_z.index(candidate_z[-1])
            
        self.target_nail = f"nail_{target_index}"
        for i, pos in enumerate(candidate_positions):
            nail_config =self.get_entity_config("nail",
                                                specific_name=f"nail_{i}",
                                                position=pos,
                                                orientation=[np.pi/2, 0, 0])
            self.config["task"]["components"].append(nail_config)
            
    def get_instruction(self, target_entity, **kwargs):
        instruction = [f"Please hang the {target_entity} on the nail in the x-aixs {self.x_order}/z-aixs {self.z_order}."]
        self.config["task"]["instructions"] = instruction
    
    def get_condition_config(self, target_entity, **kwargs):
        pass

@register.add_task("select_painting")
class SelectPaintingTask(PressButtonTask):
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)
    
    def build_from_config(self, eval=False, **kwargs):
        super().build_from_config(eval, **kwargs)
        for key, entity in self.entities.items():
            if key not in ["table", "button0", "button1", "button2", "target_box"]:
                entity.detach()
                self._arena.attach(entity)
    
    def reset_camera_views(self, index=1): # default index=1
        return super().reset_camera_views(index)
    
@register.add_task("select_painting_wo_button")
class SelectPaintingWoButtonTask(PressEntityTask):
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def build_from_config(self, eval=False, **kwargs):
        super().build_from_config(eval, **kwargs)
        # Attach paintings to arena (not as subentities of buttons)
        for key, entity in self.entities.items():
            if key not in ["table"] and "painting" in key:
                entity.detach()
                self._arena.attach(entity)

    def reset_camera_views(self, index=1):  # default index=1
        return super().reset_camera_views(index)

@register.add_task("select_single_painting_wo_button")
class SelectSinglePaintingWoButtonTask(PressEntityTask):
    """
    Task for selecting a single painting at a random position.
    NO custom build_from_config to ensure gravity works correctly (like select_toy and select_mixed).
    Painting has high mass for stable interaction.
    """
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def initialize_episode(self, physics, random_state):
        """
        Set high mass for painting in this task only, so it's stable during pushing/interaction.
        Painting will naturally settle with gravity enabled by environment.
        """
        result = super().initialize_episode(physics, random_state)

        # Set high mass for the painting entity
        for key, entity in self.entities.items():
            if key not in ["table"] and "painting" in key:
                entity.set_mass(50.0)  # Set mass to 50kg - very heavy to prevent movement

        return result

    def reset_camera_views(self, index=1):  # default index=1
        return super().reset_camera_views(index)

@register.add_task("select_mixed")
class SelectMixedTask(PressEntityTask):
    """
    Task for selecting mixed objects (fruit, book, drink, toy) by category.
    Follows select_toy pattern exactly - no custom build_from_config to ensure gravity works correctly.
    Objects spawn at default height and naturally settle with gravity enabled by environment.
    """
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

    def initialize_episode(self, physics, random_state):
        """
        Set high mass for objects in this task only, so pushing is stable.
        Books and drinks are oriented to lie flat on the table for easier manipulation.
        """
        result = super().initialize_episode(physics, random_state)

        # Set high mass for all objects (not table) to make pushing stable
        for key, entity in self.entities.items():
            if key not in ["table"] and any(cat in key for cat in ["_fruit", "_book", "_drink", "_toy"]):
                entity.set_mass(50.0)  # Set mass to 50kg - very heavy to prevent movement

        return result

    def reset_camera_views(self, index=1):  # default index=1
        return super().reset_camera_views(index)
    
@register.add_task("put_box_on_painting")
class PutBoxOnPaintingTask(SelectPaintingTask):
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)
    
    def get_expert_skill_sequence(self, physics):
        skill_sequence = [
            partial(SkillLib.pick, target_entity_name="target_box"),
            partial(SkillLib.place, target_container_name=self.target_container), 
        ]
        return skill_sequence

@register.add_task("select_painting_by_style")
class SelectPaintingByStyleTask(SelectPaintingTask):
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)

@register.add_task("put_box_on_painting_semantic")
class PutBoxOnPaintingSemanticTask(PutBoxOnPaintingTask):
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)    

@register.add_task("hang_picture_on_specific_nail")
class HangPictureTask(PrimitiveTask):
    def __init__(self, task_name, robot, **kwargs):
        super().__init__(task_name, robot=robot, **kwargs)
        self.should_terminate = False
        
    def build_from_config(self, eval=False, **kwargs):
        super().build_from_config(eval, **kwargs)
        for key in list(self.entities.keys()):
            if "nail" in key:
                nail = self.entities[key]
                nail.detach()
                self._arena.attach(nail)
    
    def initialize_episode(self, physics, random_state):
        self.should_terminate = False
        return super().initialize_episode(physics, random_state)
    
    def after_step(self, physics, random_state):
        target_entity = self.entities[f"{self.config_manager.target_entity.lower()}_painting"]
        paint_kp = target_entity.get_grasped_keypoints(physics)[-1]
        target_nail = self.entities[self.config_manager.target_nail]
        nail_kp = target_nail.get_grasped_keypoints(physics)[-1]
        distance = np.linalg.norm(paint_kp - nail_kp)
        if distance < 0.05:
            self.should_terminate = True
        return super().after_step(physics, random_state)
    
    def should_terminate_episode(self, physics):
        if hasattr(self, "conditions") and self.conditions is not None:
            condition_met = self.conditions.is_met(physics)
        else:
            condition_met = True
        if self.should_terminate and condition_met:
            terminal = True
        else:
            terminal = False
        return terminal
    
    def get_expert_skill_sequence(self, physics):
        target_entity = f"{self.target_entity.lower()}_painting"
        target_nail = self.config_manager.target_nail
        nail_pos = np.array(self.entities[target_nail].get_xpos(physics))
        skill_sequence = [
            partial(SkillLib.pick, target_entity_name=target_entity, prior_eulers=[[-np.pi, 0, 0]]),
            partial(SkillLib.lift, gripper_state=np.zeros(2)),
            partial(SkillLib.moveto, nail_pos+np.array([0.01, -0.1, 0.02]), target_quat=euler_to_quaternion(-np.pi/2, 0, 0), gripper_state=np.zeros(2)),
            partial(SkillLib.moveto, nail_pos+np.array([0.01, -0.1, 0.02]), target_quat=euler_to_quaternion(-np.pi/2, 0, 0), gripper_state=np.zeros(2))
        ]
        return skill_sequence