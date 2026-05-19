import pandas as pd
import glob
import os
from datetime import datetime

# 已知的基线 A (Baseline) 核心指标均值
base_profit = -2617.80
base_sat = 0.945
base_deg = 0.0238
base_volt = 120.0
base_reward = -42247.84  # 基线 A 的 25 轮总分均值

try:
    # 强制在 results 目录下寻找所有 data.csv
    files = glob.glob('./results/*/data.csv')
    if not files:
        print("❌ 未找到任何 data.csv 文件！评估脚本肯定在中途崩溃了，没有生成结果。")
        exit(1)
        
    # 严格按照最后修改时间寻找绝对最新文件
    latest_file = max(files, key=os.path.getmtime)
    creation_time = datetime.fromtimestamp(os.path.getmtime(latest_file)).strftime('%Y-%m-%d %H:%M:%S')
    
    print("\n" + "*"*70)
    print(f"✅ 成功定位最新数据文件: \n{latest_file}")
    print(f"⏰ 文件生成真实时间: {creation_time}")
    print("*"*70 + "\n")
    
    if "2026-04-07" not in creation_time:
        print("⚠️ 致命警告：这不是今天 (4月7日) 的评估结果！说明 evaluator_soh.py 运行失败，没有生成新数据。请先检查报错！")
        exit(1)
        
    df_F = pd.read_csv(latest_file)
    
    # 提取实验 F 核心指标均值
    profit_F = df_F['total_profits'].mean()
    sat_F = df_F['average_user_satisfaction'].mean()
    deg_F = df_F['battery_degradation_cycling'].mean()
    volt_F = df_F['voltage_violation_counter'].mean()
    reward_F = df_F['total_reward'].mean() if 'total_reward' in df_F.columns else df_F['reward'].mean()
    
    # 打印终极对比报告
    print("="*75)
    print(" 🏆 终极实验对决报告：基线 A vs 终极方案 F (百万步完全体)")
    print("="*75)
    print(f"{'核心指标':<18} | {'基线 A (无护盾)':<15} | {'实验 F (SOC动态屏蔽)':<20} | {'差异 (Delta)'}")
    print("-" * 75)
    print(f"{'总奖励 (Total Reward)':<15} | {base_reward:>10.2f}      | {reward_F:>15.2f}      | {reward_F - base_reward:>+8.2f}")
    print(f"{'经济利润 (Profit)':<15} | {base_profit:>10.2f} €   | {profit_F:>15.2f} €   | {profit_F - base_profit:>+8.2f} €")
    print(f"{'用户满意度 (Sat)':<16} | {base_sat*100:>10.1f} %   | {sat_F*100:>15.1f} %   | {(sat_F - base_sat)*100:>+8.1f} %")
    print(f"{'循环退化 (Deg)':<15} | {base_deg:>10.4f}     | {deg_F:>15.4f}     | {deg_F - base_deg:>+8.4f} ({(deg_F-base_deg)/base_deg*100:+.1f}%)")
    print(f"{'电压越限 (Volt)':<15} | {base_volt:>10.1f} 次  | {volt_F:>15.1f} 次  | {volt_F - base_volt:>+8.1f} 次")
    print("="*75)

except Exception as e:
    print(f"读取或对比时发生错误: {e}")
