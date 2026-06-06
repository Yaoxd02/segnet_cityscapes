#!/bin/bash
# 训练完成后的完整操作流程

echo "=========================================="
echo "SegNet 训练完成 - 最终处理"
echo "=========================================="

# 1. 保存结果
echo ""
echo "[1/6] 保存训练结果..."
./save_results.sh

# 2. 生成报告
echo ""
echo "[2/6] 生成训练报告..."
python generate_report.py

# 3. 完整评估
echo ""
echo "[3/6] 运行完整评估..."
python evaluate_metrics.py --model ./best_model_full.pth | tee final_evaluation.txt

# 4. 生成可视化
echo ""
echo "[4/6] 生成可视化结果..."
python visualize.py <<< "n"

# 5. 分析结果
echo ""
echo "[5/6] 分析训练结果..."
python analyze_results.py

# 6. 导出模型（可选）
echo ""
echo "[6/6] 导出部署模型..."
read -p "是否导出 TorchScript 模型？(y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python export_model.py
fi

echo ""
echo "=========================================="
echo "✅ 所有操作完成!"
echo "=========================================="
echo ""
echo "生成的文件："
echo "  - best_model_full.pth     (最佳模型)"
echo "  - training_report.txt     (训练报告)"
echo "  - final_evaluation.txt    (评估结果)"
echo "  - segnet_results_*.tar.gz (打包文件)"
echo "  - visualizations/         (可视化图片)"
echo ""
EOF

chmod +x finalize_training.sh