# Train Stop — DRL Classroom Project

A Gymnasium environment for teaching reinforcement learning: stop a train at a station using discrete actions (brake, coast, throttle). Includes manual driving, PPO training with Stable-Baselines3, and a Jupyter activity notebook.

## Quick start (Windows 10/11)

1. **Optional:** Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run manual driving** (pygame window):
   ```bash
   python manual_drive.py
   ```
   Controls: **LEFT** = brake, **RIGHT** = throttle, no key = coast. **R** = reset, **ESC** = quit, **SPACE** = slow-motion.

4. **Open the Jupyter notebook** for the full activity (setup, training, evaluation):
   ```bash
   jupyter lab
   ```
   or
   ```bash
   jupyter notebook
   ```
   Then open `trainstop_activity.ipynb`.

## Project layout

- `trainstop_env.py` — Gymnasium environment `TrainStopEnv`
- `manual_drive.py` — Manual driving with pygame
- `trainstop_activity.ipynb` — Student notebook (tasks + PPO training)
- `requirements.txt` — Python dependencies
- `README.md` — This file

## Troubleshooting (Windows)

- **pygame window not opening or “No module named 'pygame'”**  
  Run `pip install pygame` and try again. If you use WSL or a remote session, `render_mode="human"` may not show a window; use `render_mode="rgb_array"` or `None` for training.

- **Display / graphics errors**  
  Ensure Windows display drivers are up to date. If you see SDL or OpenGL errors, try closing other full-screen or GPU-heavy apps.

- **Jupyter kernel not found**  
  Install the kernel in your venv: `python -m ipykernel install --user --name trainstop`.

- **PyTorch DLL error when importing Stable-Baselines3** (`OSError: [WinError 1114] ... c10.dll`)  
  1. **Install Visual C++ Redistributable** (often the real cause): Download and install [Microsoft Visual C++ Redistributable (2015–2022) x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). Reboot if prompted, then try the notebook again.  
  2. **Force a clean CPU-only PyTorch install:**
     ```bash
     pip uninstall torch -y
     pip cache purge
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     pip install stable-baselines3
     ```
     Restart the Jupyter kernel and run the Part D cell again.  
  3. **If it still fails:** Use a **new** virtual environment (avoid OneDrive paths), then only install CPU torch and SB3:
     ```bash
     python -m venv venv2
     venv2\Scripts\activate
     pip install gymnasium numpy pygame matplotlib jupyter
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     pip install stable-baselines3
     ```
  4. **Notebook fallback:** If PyTorch still won’t load, the Part D cell will automatically use a **rule-based policy** instead of PPO so you can still run evaluation and the rest of the activity.

- **Stable-Baselines3 or Gymnasium version errors**  
  Use the versions in `requirements.txt`; if you need to pin exactly, e.g. `gymnasium==0.29.1`, add that to `requirements.txt` and reinstall.

## Training

Training is done **without** rendering (faster). In the notebook, PPO is trained for 50k timesteps by default; the agent usually learns to stop reliably within a few minutes on CPU. Use the notebook’s evaluation cells to watch the trained policy with the pygame visualizer.
"# aitrainclass" 
