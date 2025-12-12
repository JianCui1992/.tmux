# 仅保留核心修改部分，其余逻辑复用你的代码
import os
import random
import tempfile
from enum import Enum, StrEnum
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, TypeAlias, Dict, Any

import numpy as np
from numpy.testing import assert_almost_equal
import gymnasium as gym
from gymnasium import spaces
from matplotlib import animation
import matplotlib.pyplot as plt
from matplotlib import colors
from IPython.display import Image
from stable_baselines3 import A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CallbackList
from stable_baselines3.common.vec_env import VecNormalize
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn as nn
import pandas as pd


# --------------------------
# 原有GridWorld核心逻辑（复用）
# --------------------------
N_SIZE = 8
class Cell(StrEnum):
    START = "S"
    TARGET = "T"
    EMPTY = "E"
    WALL = "W"
    BOMB = "B"
    GLORY = "G"
    NUKE = "N"


class Grid:
    def __init__(self, spec: list[str]):
        self.height = len(spec)
        self.width = len(spec[0])
        self.cells = [[Cell(col) for col in [*row]] for row in spec]

    def __str__(self) -> str:
        return "\n".join([" ".join([col.value for col in row]) for row in self.cells]).strip()

    def __getitem__(self, key) -> Cell:
        x, y = key
        return self.cells[self.height - y - 1][x]


def generate_random_grid_spec(
    width: int,
    height: int,
    wall_prob: float = 0.2,
    bomb_prob: float = 0.05,
    nuke_prob: float = 0.02,
    start_pos: tuple[int, int] | None = None,
    target_pos: tuple[int, int] | None = None,
    seed: int | None = None,
) -> list[str]:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    grid = [["E" for _ in range(width)] for _ in range(height)]
    
    corners = [(0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)]
    
    if start_pos is None:
        start_x, start_y = random.choice(corners)
    else:
        start_x, start_y = start_pos
    
    if target_pos is None:
        if (start_x, start_y) == (0, 0):
            target_x, target_y = (width - 1, height - 1)
        elif (start_x, start_y) == (width - 1, 0):
            target_x, target_y = (0, height - 1)
        elif (start_x, start_y) == (0, height - 1):
            target_x, target_y = (width - 1, 0)
        else:
            target_x, target_y = (0, 0)
    else:
        target_x, target_y = target_pos
    
    path = set()
    current_x, current_y = start_x, start_y
    path.add((current_x, current_y))
    
    max_steps = width * height * 2
    steps = 0
    
    while (current_x, current_y) != (target_x, target_y) and steps < max_steps:
        steps += 1
        dx = target_x - current_x
        dy = target_y - current_y
        
        possible_moves = []
        if random.random() < 0.7:
            if dx != 0:
                possible_moves.append((1 if dx > 0 else -1, 0))
            if dy != 0:
                possible_moves.append((0, 1 if dy > 0 else -1))
        else:
            possible_moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        
        valid_moves = [
            (dx_move, dy_move) for dx_move, dy_move in possible_moves
            if 0 <= current_x + dx_move < width and 0 <= current_y + dy_move < height
        ]
        
        if valid_moves:
            dx_move, dy_move = random.choice(valid_moves)
            current_x += dx_move
            current_y += dy_move
            path.add((current_x, current_y))
        else:
            if abs(dx) + abs(dy) == 1:
                current_x, current_y = target_x, target_y
                path.add((current_x, current_y))
            break
    
    path.add((target_x, target_y))
    
    for x, y in path:
        if (x, y) != (start_x, start_y) and (x, y) != (target_x, target_y):
            grid[y][x] = "E"
    
    for y in range(height):
        for x in range(width):
            if (x, y) == (start_x, start_y) or (x, y) == (target_x, target_y) or (x, y) in path:
                continue
            
            rand = random.random()
            if rand < wall_prob:
                grid[y][x] = "W"
            elif rand < wall_prob + bomb_prob:
                grid[y][x] = "B"
            elif rand < wall_prob + bomb_prob + nuke_prob:
                grid[y][x] = "N"
    
    grid[start_y][start_x] = "S"
    grid[target_y][target_x] = "T"
    
    grid_spec = ["".join(row) for row in grid]
    
    return grid_spec


class Action(Enum):
    UP = 1
    RIGHT = 2
    DOWN = 3
    LEFT = 4


@dataclass(frozen=True)
class State:
    x: int = 0
    y: int = 0

    def pos(self) -> tuple[int, int]:
        return (self.x, self.y)


class GridMDP:
    def __init__(self, grid: Grid, start=State(), gamma=1.0):
        self.grid = grid
        self.start = start
        self.gamma = gamma
        self.all_actions = list(Action)
        self.all_states = [
            State(x, y) for x in range(0, self.grid.width) for y in range(0, self.grid.height)
        ]

    def is_terminal(self, state: State) -> bool:
        cell = self.grid[state.pos()]
        return cell in [Cell.TARGET, Cell.GLORY, Cell.BOMB, Cell.NUKE]

    def is_reachable(self, n: State) -> bool:
        return (
            n.x >= 0
            and n.x < self.grid.width
            and n.y >= 0
            and n.y < self.grid.height
            and self.grid[n.pos()] != Cell.WALL
        )

    def reward(self, state: State, action: Action, next_state: State) -> float:
        match self.grid[next_state.pos()]:
            case Cell.TARGET:
                return 10.0 * self.gamma  # 提升目标奖励
            case Cell.GLORY:
                return 20.0 * self.gamma
            case Cell.BOMB:
                return -5.0 * self.gamma
            case Cell.NUKE:
                return -20.0 * self.gamma
            case _:
                return 0.0

    def transition(self, state: State, action: Action, noise=0.0) -> dict[State, float]:
        if not self.is_reachable(state) or self.is_terminal(state):
            return {}

        def landing(candidate: State) -> State:
            return candidate if self.is_reachable(candidate) else state

        action_landings = {
            Action.UP: landing(State(state.x, state.y + 1)),
            Action.RIGHT: landing(State(state.x + 1, state.y)),
            Action.DOWN: landing(State(state.x, state.y - 1)),
            Action.LEFT: landing(State(state.x - 1, state.y)),
        }
        mistaken_actions = (
            [Action.UP, Action.DOWN]
            if action in [Action.LEFT, Action.RIGHT]
            else [Action.LEFT, Action.RIGHT]
        )

        next_state = action_landings[action]
        mistakes = [action_landings[m] for m in mistaken_actions]

        probs = defaultdict(lambda: 0.0)
        probs[next_state] = 1.0 - noise
        for m in mistakes:
            probs[m] += noise / len(mistakes)

        assert sum(probs.values()) <= 1.0
        assert_almost_equal(sum(probs.values()), 1.0)

        return probs


# --------------------------
# 优化后的Gymnasium环境
# --------------------------
class GridWorldGymEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array", "gif"], "render_fps": 10}
    
    def __init__(self, grid_spec=None, gamma=0.95, noise=0.1, render_mode=None, view_size=1):
        if grid_spec is None:
            grid_spec = generate_random_grid_spec(width=N_SIZE, height=N_SIZE, seed=random.randint(0, 10000))
        self.grid = Grid(grid_spec)
        
        self.mdp = GridMDP(self.grid, start=State(), gamma=gamma)
        self.noise = noise
        self.render_mode = render_mode
        self.view_size = view_size  # 局部观测范围
        
        self.action_space = spaces.Discrete(4)
        self.action_map = {
            0: Action.UP,
            1: Action.RIGHT,
            2: Action.DOWN,
            3: Action.LEFT
        }
        
        # 局部观测空间：view_size=1 时是 3x3=9，view_size=2 时是 5x5=25，以此类推
        # 观测维度 = (2*view_size + 1)^2 + 2 (局部网格编码 + 归一化坐标)
        local_view_dim = (2 * view_size + 1) ** 2
        obs_dim = local_view_dim + 2  # 局部观测 + 归一化坐标
        
        self.observation_space = spaces.Box(
            low=-1.0,
            high=6.0,
            shape=(obs_dim,),
            dtype=np.float32
        )
        
        # 网格编码映射
        self.cell_to_num = {
            Cell.START: 0.0,
            Cell.TARGET: 1.0,
            Cell.EMPTY: 2.0,
            Cell.WALL: 3.0,
            Cell.BOMB: 4.0,
            Cell.GLORY: 5.0,
            Cell.NUKE: 6.0
        }
        
        self.current_state = None
        self.terminated = False
        self.truncated = False
        self.step_count = 0
        self.max_steps = self.grid.width * self.grid.height * 2  # 缩短最大步数
        self.target_pos = self._find_target_pos()
        
        self.fig = None
        self.plot_data = None
        self.frames = []
        self.state_history = []
        self.reward_history = []

    def _find_target_pos(self):
        """找到目标位置"""
        for y in range(self.grid.height):
            for x in range(self.grid.width):
                if self.grid[(x, y)] == Cell.TARGET:
                    return x, y
        return 0, 0

    def _encode_grid(self):
        """编码网格为一维向量（保留用于兼容性，但不再用于观测）"""
        grid_vec = []
        for y in range(self.grid.height):
            for x in range(self.grid.width):
                cell = self.grid[(x, y)]
                grid_vec.append(self.cell_to_num[cell])
        return np.array(grid_vec, dtype=np.float32)

    def _get_local_view(self, center_x: int, center_y: int) -> np.ndarray:
        """
        获取当前位置周围的局部观测
        
        Args:
            center_x: 中心位置的 x 坐标
            center_y: 中心位置的 y 坐标
        
        Returns:
            np.ndarray: 局部观测向量，形状为 (2*view_size + 1)^2
        """
        view_dim = 2 * self.view_size + 1
        local_view = []
        
        # 从左上角开始，按行扫描
        for dy in range(-self.view_size, self.view_size + 1):
            for dx in range(-self.view_size, self.view_size + 1):
                x = center_x + dx
                y = center_y + dy
                
                # 检查是否在网格范围内
                if (0 <= x < self.grid.width and 0 <= y < self.grid.height):
                    cell = self.grid[(x, y)]
                    local_view.append(self.cell_to_num[cell])
                else:
                    # 超出边界的位置，用 WALL 值填充（表示不可达）
                    local_view.append(self.cell_to_num[Cell.WALL])
        
        return np.array(local_view, dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        """局部观测：当前位置周围的局部网格编码 + 归一化坐标"""
        # 获取局部观测
        local_view = self._get_local_view(self.current_state.x, self.current_state.y)
        
        # 归一化坐标
        x_norm = self.current_state.x / (self.grid.width - 1) if self.grid.width > 1 else 0.0
        y_norm = self.current_state.y / (self.grid.height - 1) if self.grid.height > 1 else 0.0
        pos_vec = np.array([x_norm, y_norm], dtype=np.float32)
        
        # 拼接局部观测和坐标
        return np.concatenate([local_view, pos_vec])

    def _get_info(self) -> Dict[str, Any]:
        return {
            "x": self.current_state.x,
            "y": self.current_state.y,
            "cell": self.grid[self.current_state.pos()].value,
            "is_terminal": self.mdp.is_terminal(self.current_state)
        }

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        
        # 每次reset随机生成新网格
        self.grid_spec = generate_random_grid_spec(
            width=N_SIZE,
            height=N_SIZE,
            seed=seed if seed is not None else random.randint(0, 10000),
            wall_prob=0.2,
            bomb_prob=0.05,
            nuke_prob=0.02
        )
        self.grid = Grid(self.grid_spec)
        self.mdp = GridMDP(self.grid, start=State(), gamma=self.mdp.gamma)
        self.target_pos = self._find_target_pos()
        
        self.current_state = self.mdp.start
        self.terminated = False
        self.truncated = False
        self.step_count = 0
        
        if self.render_mode == "gif":
            self.frames = []
            self.state_history = []
            self.reward_history = []
            self.state_history.append(self.current_state)
            self.reward_history.append(0.0)
        
        if self.render_mode == "human":
            self.render()
        
        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.terminated or self.truncated:
            raise gym.error.ResetNeeded("Environment is terminated/truncated, call reset() first")
        
        if isinstance(action, np.ndarray):
            action = int(action.item())
        else:
            action = int(action)
        
        original_action = self.action_map[action]
        self.step_count += 1
        
        if self.step_count >= self.max_steps:
            self.terminated = False
            self.truncated = True
            reward = 0.0
        else:
            state_probs = self.mdp.transition(self.current_state, original_action, noise=self.noise)
            
            if not state_probs:
                reward = 0.0
                self.terminated = True
                self.truncated = False
            else:
                probs = [p for s, p in state_probs.items()]
                next_states = [s for s, p in state_probs.items()]
                next_state = np.random.choice(next_states, p=probs)
                
                # 基础奖励
                base_reward = self.mdp.reward(self.current_state, original_action, next_state)
                
                # 距离奖励
                current_dist = abs(self.current_state.x - self.target_pos[0]) + abs(self.current_state.y - self.target_pos[1])
                next_dist = abs(next_state.x - self.target_pos[0]) + abs(next_state.y - self.target_pos[1])
                distance_reward = (current_dist - next_dist) * 0.1
                
                # 生存奖励
                # survival_reward = 0.01
                
                # # 总奖励
                # reward = base_reward + distance_reward + survival_reward
                # 1) 步数惩罚：鼓励更短路径（替代原先的 survival_reward=+0.01）
                step_penalty = -0.02  # 可调：-0.01 ~ -0.05
                
                # 2) 总奖励：仍保留你的距离 shaping（current_dist - next_dist）
                reward = base_reward + distance_reward + step_penalty
                
                # 3) 终点“速度奖励”：到达终点时，走得越少奖励越大
                if self.grid[next_state.pos()] == Cell.TARGET:
                    # 固定到达奖励（可选，用于强化“到终点”优先级）
                    success_bonus = 2.0
                    # 步数越少越大（剩余步数越多越大）
                    speed_bonus = 0.05 * (self.max_steps - self.step_count)  # 可调系数 0.02~0.2
                    reward += success_bonus + speed_bonus
                
                # 踩墙惩罚
                if next_state == self.current_state:
                    reward -= 0.1
                
                # 裁剪奖励
                reward = np.clip(reward, -20.0, 20.0)
                
                self.current_state = next_state
                self.terminated = self.mdp.is_terminal(self.current_state)
                self.truncated = False
        
        if self.render_mode == "gif":
            self.state_history.append(self.current_state)
            self.reward_history.append(reward)
        
        if self.render_mode == "human":
            self.render()
        
        return self._get_obs(), reward, self.terminated, self.truncated, self._get_info()

    def render(self) -> None | np.ndarray:
        if self.render_mode is None:
            return
        
        if self.render_mode == "gif":
            return
        
        if self.fig is None:
            self.fig, self.plot_data = self._plot_grid(agent_pos=self.current_state.pos())
        
        agent_x = self.current_state.x
        agent_y = self.grid.height - self.current_state.y - 1
        
        if self.plot_data.agent_marker is not None:
            self.plot_data.agent_marker.set_offsets(np.array([[agent_x, agent_y]], dtype=float))
        
        if self.render_mode == "human":
            plt.pause(0.01)
        elif self.render_mode == "rgb_array":
            self.fig.canvas.draw()
            buf = np.asarray(self.fig.canvas.buffer_rgba())
            width, height = self.fig.canvas.get_width_height()
            rgb_array = buf[:, :, :3]
            return rgb_array

    def close(self) -> None:
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None

    def _plot_grid(self, agent_pos: tuple[int, int] = None):
        plt.rcParams["figure.figsize"] = [3.5, 2.5]
        CELL_VALUES = {"S": 0, "T": 1, "E": 2, "W": 3, "B": 4, "G": 5, "N": 6}
        CMAP = colors.ListedColormap(
            ["lavender", "palegreen", "white", "gray", "lightpink", "limegreen", "red"]
        )
        CMAP_BOUNDS = [0, 1, 2, 3, 4, 5, 6, 7]
        NORM = colors.BoundaryNorm(CMAP_BOUNDS, CMAP.N)
        
        colors_matrix = np.array([[CELL_VALUES[marker.value] for marker in row] for row in self.grid.cells])
        fig, ax = plt.subplots()
        ax.imshow(colors_matrix, cmap=CMAP, norm=NORM)
        
        agent_marker = None
        if agent_pos is not None:
            agent_x, agent_y = agent_pos
            agent_marker = ax.scatter(
                agent_x,
                self.grid.height - agent_y - 1,
                s=1000,
                c="blue",
                marker="*",
                animated=True
            )
        
        ax.axes.get_xaxis().set_ticks(np.arange(self.grid.width) + 0.5)
        ax.axes.get_yaxis().set_ticks(np.arange(self.grid.height) + 0.5)
        ax.axes.get_xaxis().set_ticklabels([])
        ax.axes.get_yaxis().set_ticklabels([])
        ax.grid()
        
        class PlotData:
            def __init__(self, agent_marker, ax=None):
                self.agent_marker = agent_marker
                self.ax = ax
        
        return fig, PlotData(agent_marker, ax)

    def save_gif(self, path: str = "gridworld_animation.gif", frames_per_state: int = 10) -> None:
        if not self.state_history:
            raise ValueError("No state history captured, use render_mode='gif' during step()")
        
        import matplotlib.animation as animation
        
        returns = [0.0]
        cumulative = 0.0
        for reward in self.reward_history:
            cumulative += reward
            returns.append(cumulative)
        
        fig, plot_data = self._plot_grid(agent_pos=self.state_history[0].pos())
        
        def animate(frame):
            state_frame = frame // frames_per_state
            
            if state_frame >= len(self.state_history):
                return
            
            state = self.state_history[state_frame]
            previous_state = None if state_frame == 0 else self.state_history[state_frame - 1]
            stayed_in_place = state == previous_state
            
            new_x, new_y = (state.x, self.grid.height - state.y - 1)
            
            if frame < frames_per_state:
                plot_data.agent_marker.set_offsets(np.array([[new_x, new_y]], dtype=float))
                return
            
            old_x, old_y = plot_data.agent_marker.get_offsets()[0]
            delta_x = float(new_x - old_x) / 4.0
            delta_y = float(new_y - old_y) / 4.0
            
            anim_frame = frame % frames_per_state
            
            if anim_frame < 4:
                if stayed_in_place:
                    cur_x = new_x + 0.1 * ((-1) ** (anim_frame % 2))
                    cur_y = new_y
                else:
                    cur_x = old_x + delta_x * anim_frame
                    cur_y = old_y + delta_y * anim_frame
            else:
                cur_x = new_x
                cur_y = new_y
            
            plot_data.ax.set_title(f"Return: {returns[state_frame]:.2f}")
            plot_data.agent_marker.set_offsets(np.array([[cur_x, cur_y]], dtype=float))
        
        anim = animation.FuncAnimation(
            fig, animate,
            frames=len(self.state_history) * frames_per_state,
            interval=50
        )
        
        if not path.endswith('.gif'):
            path += '.gif'
        
        dirname = os.path.dirname(path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        
        writergif = animation.PillowWriter(fps=20)
        anim.save(path, writer=writergif)
        plt.close(fig)
        
        print(f"GIF saved to {path}")


# --------------------------
# 优化后的回调函数
# --------------------------
class TrainingMetricsCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.value_losses = []
        self.policy_losses = []
        self.entropy_losses = []
        self.learning_rates = []
        self.timesteps = []
        self.update_counter = 0
        
    def _on_step(self) -> bool:
        if len(self.locals.get("infos", [])) > 0:
            for info in self.locals["infos"]:
                if "episode" in info:
                    self.episode_rewards.append(info["episode"]["r"])
                    self.episode_lengths.append(info["episode"]["l"])
        
        self.timesteps.append(self.num_timesteps)
        return True
    
    def _on_rollout_end(self) -> None:
        if hasattr(self.model, "logger"):
            logger_dict = self.model.logger.name_to_value
            
            if "train/value_loss" in logger_dict:
                self.value_losses.append(logger_dict["train/value_loss"])
            if "train/policy_loss" in logger_dict:
                self.policy_losses.append(logger_dict["train/policy_loss"])
            if "train/entropy_loss" in logger_dict:
                self.entropy_losses.append(logger_dict["train/entropy_loss"])
            if "train/learning_rate" in logger_dict:
                self.learning_rates.append(logger_dict["train/learning_rate"])
        
        self.update_counter += 1


class LRCallback(BaseCallback):
    """学习率余弦退火回调"""
    def __init__(self, total_timesteps, verbose=0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.scheduler = None

    def _on_step(self) -> bool:
        """必需的抽象方法实现"""
        return True

    def _on_training_start(self):
        self.scheduler = CosineAnnealingLR(
            self.model.policy.optimizer,
            T_max=self.total_timesteps // self.model.n_steps,
            eta_min=3e-5
        )

    def _on_rollout_end(self):
        if self.scheduler is not None:
            self.scheduler.step()


class EarlyStopCallback(BaseCallback):
    """早停回调"""
    def __init__(self, verbose=0, patience=5, reward_threshold=8.0):
        super().__init__(verbose)
        self.patience = patience
        self.reward_threshold = reward_threshold
        self.best_mean_reward = -np.inf
        self.patience_counter = 0

    def _on_step(self) -> bool:
        if hasattr(self.model, 'eval_callback') and len(self.model.eval_callback.last_mean_rewards) > 0:
            current_mean = self.model.eval_callback.last_mean_rewards[-1]
            if current_mean > self.best_mean_reward:
                self.best_mean_reward = current_mean
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            if current_mean >= self.reward_threshold and self.patience_counter >= self.patience:
                print(f"\n早停触发：平均奖励 {current_mean:.2f} ≥ 阈值 {self.reward_threshold}，且连续{self.patience}次无提升")
                return False
        return True


def plot_training_curves(callback: TrainingMetricsCallback, save_path: str = "training_curves.png"):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Policy Gradient (A2C) Training Convergence Curves", fontsize=16, fontweight="bold")
    
    if len(callback.episode_rewards) > 0:
        axes[0, 0].plot(callback.episode_rewards, alpha=0.6, linewidth=1)
        if len(callback.episode_rewards) > 10:
            window = min(50, len(callback.episode_rewards) // 10)
            moving_avg = pd.Series(callback.episode_rewards).rolling(window=window).mean()
            axes[0, 0].plot(moving_avg, color='red', linewidth=2, label=f'移动平均 (窗口={window})')
            axes[0, 0].legend()
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Episode Reward")
        axes[0, 0].set_title("Episode Reward")
        axes[0, 0].grid(True, alpha=0.3)
    else:
        axes[0, 0].text(0.5, 0.5, "无数据", ha='center', va='center', transform=axes[0, 0].transAxes)
        axes[0, 0].set_title("Episode Reward (No Data)")
    
    if len(callback.episode_lengths) > 0:
        axes[0, 1].plot(callback.episode_lengths, alpha=0.6, linewidth=1, color='green')
        if len(callback.episode_lengths) > 10:
            window = min(50, len(callback.episode_lengths) // 10)
            moving_avg = pd.Series(callback.episode_lengths).rolling(window=window).mean()
            axes[0, 1].plot(moving_avg, color='red', linewidth=2, label=f'移动平均 (窗口={window})')
            axes[0, 1].legend()
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Episode Length")
        axes[0, 1].set_title("Episode Length")
        axes[0, 1].grid(True, alpha=0.3)
    else:
        axes[0, 1].text(0.5, 0.5, "无数据", ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title("Episode Length (No Data)")
    
    if len(callback.value_losses) > 0:
        axes[0, 2].plot(callback.value_losses, alpha=0.6, linewidth=1, color='purple')
        if len(callback.value_losses) > 10:
            window = min(50, len(callback.value_losses) // 10)
            moving_avg = pd.Series(callback.value_losses).rolling(window=window).mean()
            axes[0, 2].plot(moving_avg, color='red', linewidth=2, label=f'移动平均 (窗口={window})')
            axes[0, 2].legend()
        axes[0, 2].set_xlabel("Training Step")
        axes[0, 2].set_ylabel("Value Loss")
        axes[0, 2].set_title("Value Loss")
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].set_yscale('log')
    else:
        axes[0, 2].text(0.5, 0.5, "无数据", ha='center', va='center', transform=axes[0, 2].transAxes)
        axes[0, 2].set_title("Value Loss (No Data)")
    
    if len(callback.policy_losses) > 0:
        axes[1, 0].plot(callback.policy_losses, alpha=0.6, linewidth=1, color='orange')
        if len(callback.policy_losses) > 10:
            window = min(50, len(callback.policy_losses) // 10)
            moving_avg = pd.Series(callback.policy_losses).rolling(window=window).mean()
            axes[1, 0].plot(moving_avg, color='red', linewidth=2, label=f'移动平均 (窗口={window})')
            axes[1, 0].legend()
        axes[1, 0].set_xlabel("Training Step")
        axes[1, 0].set_ylabel("Policy Loss")
        axes[1, 0].set_title("Policy Loss")
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')
    else:
        axes[1, 0].text(0.5, 0.5, "无数据", ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title("Policy Loss (No Data)")
    
    if len(callback.entropy_losses) > 0:
        axes[1, 1].plot(callback.entropy_losses, alpha=0.6, linewidth=1, color='brown')
        if len(callback.entropy_losses) > 10:
            window = min(50, len(callback.entropy_losses) // 10)
            moving_avg = pd.Series(callback.entropy_losses).rolling(window=window).mean()
            axes[1, 1].plot(moving_avg, color='red', linewidth=2, label=f'移动平均 (窗口={window})')
            axes[1, 1].legend()
        axes[1, 1].set_xlabel("Training Step")
        axes[1, 1].set_ylabel("Entropy Loss")
        axes[1, 1].set_title("Entropy Loss (Exploration)")
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, "无数据", ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("Entropy Loss (Exploration) (No Data)")
    
    if len(callback.learning_rates) > 0:
        axes[1, 2].plot(callback.learning_rates, alpha=0.6, linewidth=1, color='teal')
        axes[1, 2].set_xlabel("Training Step")
        axes[1, 2].set_ylabel("Learning Rate")
        axes[1, 2].set_title("Learning Rate")
        axes[1, 2].grid(True, alpha=0.3)
    else:
        axes[1, 2].text(0.5, 0.5, "无数据", ha='center', va='center', transform=axes[1, 2].transAxes)
        axes[1, 2].set_title("Learning Rate (No Data)")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练曲线已保存到: {save_path}")
    plt.close()


# --------------------------
# 优化后的训练函数
# --------------------------
def train_policy_gradient(total_timesteps=1000_000_000, plot_curves=True, view_size=1):
    # 1. 创建向量化环境（带归一化）
    vec_env = make_vec_env(lambda: GridWorldGymEnv(noise=0.1, view_size=view_size), n_envs=16)
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0
    )
    
    # 2. 创建评估环境
    eval_env = GridWorldGymEnv(noise=0.1, view_size=view_size)
    eval_env = VecNormalize(
        make_vec_env(lambda: eval_env, n_envs=1),
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        training=False  # 评估环境不更新归一化统计
    )
    
    # 3. 回调函数
    metrics_callback = TrainingMetricsCallback()
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=None,
        log_path=None,
        eval_freq=1000,
        deterministic=True,
        render=False,
        verbose=1
    )
    lr_callback = LRCallback(total_timesteps=total_timesteps)
    early_stop_callback = EarlyStopCallback(patience=5, reward_threshold=8.0)
    callback_list = CallbackList([metrics_callback, eval_callback, lr_callback, early_stop_callback])
    
    # 4. 初始化A2C
    model = A2C(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        gamma=0.95,
        n_steps=16,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        rms_prop_eps=1e-5,
        verbose=1,
        policy_kwargs={
            "net_arch": [256, 256],
            "activation_fn": nn.ReLU,
        },
    )
    
    # 5. 训练模型
    print("\n开始训练A2C（Policy Gradient）...")
    print(f"总训练步数: {total_timesteps}")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback_list,
        progress_bar=True
    )
    model.save("gridworld_a2c_optimized")
    
    # 6. 绘制训练曲线
    if plot_curves:
        print("\n绘制训练收敛曲线...")
        plot_training_curves(metrics_callback, save_path="a2c_training_curves_optimized.png")
    
    # 7. 评估模型
    print("\n评估训练后的模型...")
    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=10, render=False
    )
    print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")
    
    # 8. 可视化测试
    print("\n运行测试episode并生成GIF...")
    test_env = GridWorldGymEnv(noise=0.1, render_mode="gif", view_size=view_size)
    # 手动归一化测试环境的观测（匹配训练环境）
    test_env_obs, info = test_env.reset()
    test_env_obs = (test_env_obs - vec_env.obs_rms.mean) / np.sqrt(vec_env.obs_rms.var + 1e-8)
    
    total_reward = 0
    while True:
        action, _states = model.predict(test_env_obs, deterministic=True)
        obs, reward, terminated, truncated, info = test_env.step(action)
        # 归一化新观测
        obs = (obs - vec_env.obs_rms.mean) / np.sqrt(vec_env.obs_rms.var + 1e-8)
        test_env_obs = obs
        total_reward += reward
        
        if terminated or truncated:
            break
    
    test_env.save_gif("gridworld_test_optimized.gif")
    test_env.close()
    print(f"测试Episode总奖励: {total_reward:.2f}")
    print("测试GIF已保存为 gridworld_test_optimized.gif")


if __name__ == "__main__":
    train_policy_gradient(total_timesteps=2_000_000, view_size=1)
