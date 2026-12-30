# 双预算专用实验

仅限本次离线验证或明确要求严格预算的实验。每次使用前先告知用户用途和范围。不得替换正式训练逻辑或自动合入正式分支。程序必须明确传入 --strict-offline。禁止使用本实验数据推算重新训练后的精度。

预算 G 为 G21 的精确终点，P 为公共减少率 50% 和 55%。均允许各 ±0.5 个百分点。实验对象为 ResNet-56 Option A，均匀删除 536 个依赖组。剩余可达性以今后允许仅删除内部组为充分条件。在既定共享组与层最小宽度下，五类内部通道的可达性和当前最少替换是精确的。若要允许未来继续改变共享组，当前不可达不是全局不可达证明。

从独立工作树执行 python strict/validate.py --strict-offline，目录相对工作树固定。冻结评价只读取 checkpoint、使用 eval 模式和已存准则，不更新梯度、BN 或参数。报告中的替换组数按单侧计算。

## 使用边界和复核

仅在事先告知用户后使用。保持工作树与 phase11_seed42、phase13_seed42 镜像同级。所有入口要求 --strict-offline，不允许 Python -O。输出位于同级 strict56_results，再运行前另行隔离已有数据。

1. validate.py 生成逐期检查及真实检查点与补掩码的候选清单。cumulative.py 生成连续回放清单与历史得分下的结构多样性。floors.py 生成跨阶段首块下限敏感性清单。
2. 每套任务都在独立空远程目录运行。依次将根目录、cumulative、floors 的状态 JSON 单独放入各自 plans 目录。保留代码目录相对布局和原 checkpoint，只调用 strict/launch.py --strict-offline。服务器端使用四卡冻结前向。不得调起 phase11 或 phase12 的训练入口。
3. 三轮 measured 目录与 status 分别存入 strict56_results 下的 frozen、pathcheck、floorcheck。执行 analyze.py 和 endpoints.py 并传入同一标志。评估所有阶段均只使用已有日志与检查点，不应用于正式训练。补掩码状态不能代替对应训练轮的真实权重。

## 公共预算搜索

本节仍需事先告知用户，限独立工作树和冻结实验。以 strict/ 下的 grid.py、screen.py、tight.py、refine.py 顺序执行，各脚本均传 --strict-offline。输出目录 ../fair56。初筛以单次换组最大成本变化为保守下界。紧容差复用宽容差下界，只会多保留待测点。

fair_plans.py 依次用默认、追加 --tight 和追加 --fine 生成三套清单。每轮都使用同一版本代码，按前文的独立目录规则分别运行 launch.py，只传入对应的 plans、tight_plans、tight_fine_plans 清单。在 ../fair56 下分别同步至 frozen、tight_frozen、tight_fine_frozen。对 fair_eval.py 采用对应三组参数，再执行 fair_summary.py、fair_report.py。每条入口都须先传 --strict-offline。

网格代码 T、R、M、L 与对照 G、P 对应宽容差，tight_ 前缀代表窄容差，tight_fine_ 为局部细化。具体数值见 overview.csv。按最大终点变化、最大调整期数、终点变化总量依次筛选，冻结结果仅作探索性评估。调整后的历史分数不会自动更新，不能据此推断正式训练排名。
