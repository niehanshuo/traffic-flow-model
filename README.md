# 道路占有率与通行流量模型分析

本仓库提供课程项目的 Python 分析代码与 Streamlit 在线演示。

## 在线演示部署

本项目使用 Streamlit Community Cloud。部署时选择本仓库、分支 `main`、入口文件 `app.py`。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 数据与方法

- 数据：检测站 404907 的 54 组占有率分箱均值
- 响应变量：`flow_vph`
- 自变量：`occupancy`
- 拟合：原始流量尺度上的等权最小二乘
- 模型：二次多项式 M1、指数模型 M2、幂指数模型 M3

注意：模型数学峰值不应直接解释为道路实际通行能力或拥堵阈值。
