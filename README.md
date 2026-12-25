# MagWall-Climber

磁吸式爬壁机器人控制工程，包含 MuJoCo 仿真、船内舱越障任务、机器人模型和真机控制代码入口。

## 代码组织

- `sim/` 保存 MuJoCo 平面运动、磁吸模型、船内舱越障任务和测试
- `robot/` 用于保存真机控制、硬件接口和设备配置
- `model/` 保存机器人 URDF、船内舱 MJCF、碰撞网格和 CAD 源文件
- `docs/` 保存中期汇报报告、图片和仿真视频
- `requirements.txt` 汇总 Python 运行依赖

仿真与真机代码共用同一个仓库。两部分保持统一的关节名称、履带分组、磁吸分组和运动指令接口，便于使用同一套任务参数进行对照测试。

MuJoCo 平面模型以 `model/DrillingRobot_V6_3D_mujoco.urdf` 为基础，支持在钢板上前进、后退、驻停和左右差速转向。默认场景是竖直钢板，`--incline 0` 切换为水平面。

## 运行

从仓库根目录运行。已有包含 MuJoCo 的 Conda 环境时可以直接使用，例如本机的 `rm_isaaclab` 环境。

```bash
conda run --no-capture-output -n rm_isaaclab python sim/magwall.py --wasd
```

点击仿真窗口后，按住 **W/S** 前进或后退，按住 **A/D** 左转或右转。可以组合按键，例如 **W+A** 边前进边左转。松开按键或切走窗口时，控制器回到零速度目标。按 **Esc** 退出。

在 WASD 窗口中，按住鼠标**左键拖动**可旋转视角，按住**右键拖动**可平移视角，**滚轮**缩放。按 **R** 恢复跟随机器人的初始视角。

手动模式默认使用 **0.12 m/s** 的纵向速度和 **0.40 rad/s** 的转向角速度。可通过 `--speed` 和 `--yaw-rate` 调整。使用 `--wasd --incline 0` 可在水平面手动驾驶。

首次安装可先用系统的 `python3` 创建虚拟环境，再运行仿真。无参数时依次运行驻停、前进、后退、左转、右转和再次驻停。

```bash
python3 -m venv ~/.venvs/magwall-climber
source ~/.venvs/magwall-climber/bin/activate
python -m pip install -r requirements.txt
python sim/magwall.py --wasd
python sim/magwall.py
python sim/magwall.py --speed 0.10 --yaw-rate 0.40 --duration 5 --viewer
python sim/magwall.py --incline 0 --rear-magnet 0 --front-magnet 0
python -m unittest discover -s sim
```

`--speed` 是车体纵向速度，单位 m/s，负值表示后退。`--yaw-rate` 是绕钢板外法向的角速度，单位 rad/s，正值左转，负值右转。只给角速度指令即可原地转向，接触侧滑仍会使车体中心少量移动。`--rear-magnet` 和 `--front-magnet` 分别设置 J4 和 J5 的目标角度，单位为度。报告中的 uphill、left 是相对于钢板坐标系的位移，yaw 是航向变化。

从 Python 调用时使用 `from sim.magwall import PlanarClimber`。每次 `robot.step(speed, yaw_rate)` 推进 1 ms，`robot.set_magnets(rear_degrees, front_degrees)` 可在运行时调整磁开关。

## 船内舱场景

在仓库根目录运行以下命令，分别查看船舱或在舱内驾驶机器人。

```bash
conda run --no-capture-output -n rm_isaaclab python -m mujoco.viewer --mjcf model/ship_cabin.xml
conda run --no-capture-output -n rm_isaaclab python sim/magwall.py --scene ship --wasd
```

`model/ship_cabin.xml` 加载由 Gmsh 从 `model/船内舱(1).STEP` 转出的 `model/ship_cabin.obj`，长度单位为米。舱体长 15 m，长轴沿仿真 X 轴，开口朝 −Y。CAD 中位于 Y = −0.9 m 的无孔长侧板是仿真的底板，内表面位于 Z = 0。舱壁、隔板和加强筋参与碰撞。五块隔板的 400 × 600 mm 人孔均保留在碰撞几何中，孔的圆弧边缘用直线段近似。三块中间隔板的下筋板距底板 573.5 mm，向机器人来向伸出 100 mm。

`--scene ship` 默认使用 `--incline 0`，底板水平，机器人从底板中段出发，沿舱体长轴朝 +X。可用 `--incline` 指定 0° 到 90° 的底板倾角。舱壁、底板和隔板可被磁吸。加强筋参与碰撞和摩擦，并会遮挡磁极射线。省略 `--wasd` 可在底板运行自动行驶演示。

自动任务从底板正对 X = −7 m 的带孔隔板出发。前组先吸附在筋板下方，后组再从底板转到同一片立面。确认四条履带均在支撑后，后组沿立面上移，前组绕开筋板并穿孔。前组吸附隔板远侧后，后组释放、绕筋并穿孔。两组随后交替从远侧隔板换到底板，最终在下一舱四履带驻停。完整任务用时约 40.1 秒仿真时间。动作步骤与仿真截图见[跨越动作规划与控制报告](docs/跨越动作规划与控制.md)。

```bash
conda run --no-capture-output -n rm_isaaclab python -m sim.ship_mission --viewer
```

去掉 `--viewer` 可无窗口运行。可用 `--stage bulkhead` 在四条履带均吸附于筋板下方后停止。`--stage wall` 可单独查看侧壁攀爬演示。以下命令从筋板下方双组贴壁的姿态验证绕筋、穿孔和下降到底板。

```bash
conda run --no-capture-output -n rm_isaaclab python -m sim.ship_mission --probe-aperture --viewer
```

自动任务按 MuJoCo 3.10.0 的接触行为配置。直接攀爬隔板阶段的铰链与各履带摆动关节扭矩上限为 65 N·m 和 32 N·m。穿孔阶段，铰链、后组摆动和前组摆动上限分别为 65、32 和 20 N·m。远侧下降时使用 60 N·m 的铰链上限和 20 N·m 的履带摆动上限。这些为暂定的仿真值。履带采用等效带速执行器，磁力和摩擦参数仍需实机标定。

## 模型参数

- 每个磁开关对应一组额定吸力 1900 N，在两条履带上均分为四个等效磁极。各点按开关关节实际角度和板面法向间隙计算 `F = 475 × sin²(θ) × exp(−g/0.004)`。船舱中每个点沿极面朝向用五条射线分摊额定吸力，命中后的吸力按磁极朝向与钢面法向的夹角加权。作用点与 4 mm 衰减长度均为建模假设。
- 履带与钢板的切向摩擦系数取 **0.65**，作为干燥橡胶履带接触钢板的仿真初值。MuJoCo 解算单边法向接触和库仑摩擦，履带运动通过接触切向速度目标实现。
- 28 齿、8 mm 节距给出每圈带长 **0.224 m**，节圆等效半径约 **35.65 mm**，带速为 `RPM × 0.224 / 60`。示例沿用 URDF 标注的 **10 rad/s** 轴速上限。
- 控制器用车体速度和偏航角速度做 PI 闭环，把修正后的纵向与转向指令分配给左右履带，同侧前后同步。转向使用 **0.85 m** 的有效履带间距来补偿仿真侧滑，几何间距为 **0.34 m**。
- 平面试验把 J2 保持在 0°，四个履带摆动关节保持在 −5°。驱动采用理想速度执行器。实机应用需要实测电机可用扭矩，并标定磁力曲线和转向补偿。

### 三种船舱的自动越障任务

`--scene ship` 沿用新版船舱的筋下双组贴壁路线。另外两种 CAD 已分别转换为独立的 OBJ 和 MJCF 场景，可使用同一任务入口。

| 场景 | STEP | 筋板下缘高度 | 人孔宽 × 高 |
| --- | --- | --- | --- |
| `ship` | 船内舱(1).STEP | 573.5 mm | 400 × 600 mm |
| `ship-old` | 船内舱.STEP | 377.5 mm | 600 × 800 mm |
| `ship-350` | 船内舱_350.STEP | 123.5 mm | 400 × 600 mm |

旧版在底板竖起机架后由后组驱动至隔板直角，核实后机架触地承载，再将后履带顺时针旋转约 30°，利用三角履带的相邻面吸附立面。后组立面支撑期间前组穿孔，随后沿远侧隔板接力下降。350 版人孔位于 Z = 150–750 mm，前组可直接吸附筋板上方的孔缘钢面，利用后组底板支撑穿孔并先落到下一舱底板，再由前组牵引抬起的后组通过人孔。

```bash
conda run --no-capture-output -n rm_isaaclab python -m sim.ship_mission --scene ship-old --viewer
conda run --no-capture-output -n rm_isaaclab python -m sim.ship_mission --scene ship-350 --viewer
```

在这两种场景下，`--stage bulkhead` 分别在后组贴稳立面、前组贴稳低筋上方钢面时停止。`--probe-aperture` 从相应贴壁参考姿态开始执行剩余的穿越和落地。

最新完整动力学复测中，旧版用时约 44.4 秒，高筋版 40.1 秒，350 版 25.7 秒。旧版后机架落地时实测法向支撑力为 23.7 N，后履带换面后的吸力约 1.90 kN。仿真假设后组三角履带相邻两面均能提供磁吸，换面时两面共享 1.90 kN 的额定吸力，磁吸覆盖面需由实机确认。高筋版在抬后组时降低关节控制增益并重置积分。350 版提升后组穿孔高度，后组穿孔和下降阶段未检测到隔板接触。三个场景均未检测到筋板接触，最终均在下一舱底板四履带驻停。

新版视频采用固定 X–Z 正交侧视，显示隔板中心剖切，隔板和筋板呈绿色。画面无标题和字幕，按旧版、高筋版、350 版的顺序播放，仿真时间按原速呈现，各段结束时保留约 0.9 秒的驻停画面。

- [三种船内舱 MuJoCo 侧视对比视频](docs/三种船内舱-侧视对比.mp4)
