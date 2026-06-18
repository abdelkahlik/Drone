# ==========================================
# 0. AUTOMATISCHE INSTALLATION DER BIBLIOTHEKEN
# ==========================================
import sys
import subprocess

def install_and_import(package, import_name=None):
    if import_name is None:
        import_name = package.split('[')[0]
    try:
        __import__(import_name)
    except ImportError:
        print(f"Präventiv-Installation: '{package}' wird installiert...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

required_packages = {"gymnasium": "gymnasium", "stable-baselines3[extra]": "stable_baselines3", "numpy": "numpy", "matplotlib": "matplotlib"}
for package, import_name in required_packages.items():
    install_and_import(package, import_name)

# ==========================================
# 1. REGULÄRE IMPORTE
# ==========================================
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.callbacks import BaseCallback
import time
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Button

# Globaler Speicher für den menschlichen Tastendruck (Videospiel-Steuerung)
MENSCH_AKTION = np.array([0.0, 0.0, 0.0], dtype=np.float32)

NUR_VISUALISIEREN = False  
TRAININGSZEIT_SEKUNDEN = 5 * 60  

class TimeLimitCallback(BaseCallback):
    def __init__(self, max_time_seconds, verbose=0):
        super(TimeLimitCallback, self).__init__(verbose)
        self.max_time_seconds = max_time_seconds
        self.start_time = None
    def _on_training_start(self) -> None:
        self.start_time = time.time()
    def _on_step(self) -> bool:
        if (time.time() - self.start_time) >= self.max_time_seconds:
            return False  
        return True

# ==========================================
# 2. DIE MULTI-OBSTACLE 3D DROHNEN-UMGEBUNG
# ==========================================
class DroneMultiObstacleEnv3D(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super(DroneMultiObstacleEnv3D, self).__init__()
        self.render_mode = render_mode
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-20.0, high=20.0, shape=(15,), dtype=np.float32)
        self.target_pos = np.array([12.0, 5.0, 5.0], dtype=np.float32)      
        
        self.obstacles = [
            {"pos": np.array([4.0, 6.5, 5.0], dtype=np.float32), "radius": 1.6},  
            {"pos": np.array([8.0, 3.5, 5.0], dtype=np.float32), "radius": 1.6}   
        ]
        
        self.fig = None
        self.ax = None
        self.drone_marker = None
        self.crash_points = []
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.drone_pos = np.array([0.0, 5.0, 5.0], dtype=np.float32)
        self.drone_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.step_count = 0
        # Checkpoints zurücksetzen
        self.checkpoint_1_reached = False
        self.checkpoint_2_reached = False
        return self._get_obs(), {}

    def _get_obs(self):
        return np.concatenate([self.drone_pos, self.drone_vel, self.target_pos, self.obstacles[0]["pos"], self.obstacles[1]["pos"]]).astype(np.float32)

    def step(self, action):
        old_drone_pos = self.drone_pos.copy()
        self.step_count += 1
        
        self.drone_vel = self.drone_vel * 0.85 + action * 0.2
        self.drone_vel = np.clip(self.drone_vel, -3.0, 3.0) 
        self.drone_pos += self.drone_vel

        dist_to_target = np.linalg.norm(self.drone_pos - self.target_pos)
        reward = 0.0
        terminated, truncated = False, False

        reward -= dist_to_target * 0.1
        
        # Anti-Starre-Belohnung
        progress_x = self.drone_pos[0] - old_drone_pos[0]
        reward += progress_x * 2.0  

        # ==========================================
        # NEU: PROGRESSIVE CHECKPOINTS (DEINE IDEE)
        # ==========================================
        # Wenn Hindernis 1 (X=4.0) erfolgreich passiert wurde
        if self.drone_pos[0] > 4.5 and not self.checkpoint_1_reached:
            reward += 300.0  
            self.checkpoint_1_reached = True
            print("-> CHECKPOINT 1 ERREICHT (+300 Bonus!)")

        # Wenn Hindernis 2 (X=8.0) erfolgreich passiert wurde
        if self.drone_pos[0] > 8.5 and not self.checkpoint_2_reached:
            reward += 500.0  # Höhere Belohnung, da näher am Ziel!
            self.checkpoint_2_reached = True
            print("-> CHECKPOINT 2 ERREICHT (+500 Bonus! Kurs beibehalten!)")

        # Kollisionsprüfung
        for idx, obs in enumerate(self.obstacles):
            if np.linalg.norm(self.drone_pos - obs["pos"]) < obs["radius"]:
                reward -= 1000.0  
                terminated = True
                print(f"-> CRASH! Hindernis {idx + 1} getroffen.")
                self.crash_points.append(self.drone_pos.copy())
                break

        if dist_to_target < 0.6:
            reward += 1000.0  
            terminated = True
            print("-> ZIEL ERREICHT! MEISTERHAFT!")

        if (not terminated and (np.any(self.drone_pos < -2) or self.drone_pos[0] > 16 or self.drone_pos[1] > 12 or self.drone_pos[2] > 12)):
            reward -= 1000.0
            terminated = True
            print("-> AUS DER BAHN GEFLOGEN!")
            self.crash_points.append(self.drone_pos.copy())

        if self.step_count >= 200:
            truncated = True

        return self._get_obs(), float(reward), terminated, truncated, {}

    def init_render_window(self):
        plt.ion()
        self.fig = plt.figure(figsize=(9, 7))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.fig.subplots_adjust(bottom=0.15)
        
        self.ax.set_xlim(-2, 16)
        self.ax.set_ylim(-2, 12)
        self.ax.set_zlim(-2, 12)
        self.ax.set_xlabel('X (Fortschritt)')
        self.ax.set_ylabel('Y (Tastatur Links/Rechts)')
        self.ax.set_zlabel('Z (Tastatur Hoch/Runter)')
        self.ax.set_title("Interaktives Videospiel-Cockpit")
        
        self.ax.scatter(0, 5, 5, color='green', s=120, label='Start A')
        self.ax.scatter(self.target_pos[0], self.target_pos[1], self.target_pos[2], color='blue', marker='*', s=200, label='Ziel B')
        
        for obs in self.obstacles:
            self.ax.scatter(obs["pos"][0], obs["pos"][1], obs["pos"][2], color='red', s=400, alpha=0.6)

        self.drone_marker = self.ax.scatter([], [], [], color='black', s=90)

        # ==========================================
        # NEU: EVENT LISTENER FÜR DIE TASTATUR (VIDEOPHIL)
        # ==========================================
        def on_key_press(event):
            global MENSCH_AKTION
            if event.key == 'up':    MENSCH_AKTION[2] = 1.0   # Hochfliegen
            if event.key == 'down':  MENSCH_AKTION[2] = -1.0  # Runterfliegen
            if event.key == 'left':  MENSCH_AKTION[1] = 1.0   # Nach links ausweichen
            if event.key == 'right': MENSCH_AKTION[1] = -1.0  # Nach rechts ausweichen
            if event.key == ' ':     MENSCH_AKTION[0] = 1.0   # Vorwärtsschub (Leertaste)

        def on_key_release(event):
            global MENSCH_AKTION
            if event.key in ['up', 'down']: self.drone_vel[2] = 0; MENSCH_AKTION[2] = 0.0
            if event.key in ['left', 'right']: self.drone_vel[1] = 0; MENSCH_AKTION[1] = 0.0
            if event.key == ' ': MENSCH_AKTION[0] = 0.0

        self.fig.canvas.mpl_connect('key_press_event', on_key_press)
        self.fig.canvas.mpl_connect('key_release_event', on_key_release)

    def render(self):
        if self.render_mode == "human":
            if self.fig is None: self.init_render_window()
            self.drone_marker._offsets3d = (np.array([self.drone_pos[0]]), np.array([self.drone_pos[1]]), np.array([self.drone_pos[2]]))
            if len(self.crash_points) > 0:
                cp = self.crash_points[-1]
                self.ax.scatter(cp[0], cp[1], cp[2], color='darkred', marker='X', s=150, linewidths=3)
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

def plot_learning_curve(log_dir):
    x, y = ts2xy(load_results(log_dir), 'timesteps')
    if len(x) == 0: return
    window = max(int(len(y) / 15), 1)
    smoothed_y = np.convolve(y, np.ones(window)/window, mode='valid')
    plt.figure(figsize=(9, 5))
    plt.plot(x, y, alpha=0.15, color='blue', label='Rohdaten')
    plt.plot(x[window-1:], smoothed_y, color='darkblue', linewidth=2.5, label='Lernerfolg mit Checkpoints')
    plt.title('Lernkurve der Checkpoint-Belohnungen')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    log_dir = "./logs/"
    os.makedirs(log_dir, exist_ok=True)
    base_env = DroneMultiObstacleEnv3D()
    env = Monitor(base_env, log_dir)
    final_model_path = "ppo_drone_slalom_model"

    if not NUR_VISUALISIEREN:
        print(f"\n--- CHECKPOINT-TRAINING STARTET (5 MINUTEN) ---")
        time_callback = TimeLimitCallback(max_time_seconds=TRAININGSZEIT_SEKUNDEN, verbose=1)
        model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003, n_steps=512)
        model.learn(total_timesteps=2000000, callback=time_callback)
        model.save(final_model_path)
        NUR_VISUALISIEREN = True

    plot_learning_curve(log_dir)

    print("\n--- COCKPIT BEREIT: STEURE MIT DEN PFEILTASTEN UND SPACE! ---")
    render_env = DroneMultiObstacleEnv3D(render_mode="human")
    model = PPO.load(final_model_path)
    render_env.render()

    def on_button_clicked(event):
        global MENSCH_AKTION
        btn_start.disconnect(btn_start.cid)
        obs, info = render_env.reset()
        terminated, truncated = False, False
        
        while not (terminated or truncated):
            # Prüfen, ob du gerade eine Taste drückst (Videospiel-Eingriff)
            if np.any(MENSCH_AKTION != 0.0):
                action = MENSCH_AKTION  # Nutze deine manuelle Lenkung!
            else:
                action, _states = model.predict(obs, deterministic=True)  # Nutze die KI
                
            obs, reward, terminated, truncated, info = render_env.step(action)
            render_env.render()
            time.sleep(0.03)  # Perfekte Videospiel-Geschwindigkeit zum Reagieren!
            
        print("[API] Flug beendet.")
        btn_start.cid = btn_start.on_clicked(on_button_clicked)

    ax_button = render_env.fig.add_axes([0.15, 0.03, 0.25, 0.06])
    btn_start = Button(ax_button, 'Flug starten', color='lightgreen', hovercolor='green')
    btn_start.cid = btn_start.on_clicked(on_button_clicked)
    plt.ioff()
    plt.show()
