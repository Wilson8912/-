import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ================= 数据集 =================
class FaultDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ================= MLP 模型 =================
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim=None, task="class"):
        super(MLP, self).__init__()
        self.task = task
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        if task == "class":   # 分类任务
            self.fc = nn.Sequential(
                nn.Linear(64, output_dim),
                nn.LogSoftmax(dim=1)   # 稳定版 softmax
            )
        else:                 # 回归任务
            self.fc = nn.Linear(64, 1)

    def forward(self, x):
        out = self.shared(x)
        out = self.fc(out)
        if self.task == "class":
            return out
        else:
            return out.squeeze(1)

# ================= 训练函数 =================
def train_model(model, train_loader, val_loader, test_loader, device, task="class", num_epochs=10):
    if task == "class":
        criterion = nn.NLLLoss()
    else:
        criterion = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    for epoch in range(num_epochs):
        # ------- 训练 -------
        model.train()
        train_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()
            outputs = model(X)
            if task == "class":
                y = y.long()
                loss = criterion(outputs, y)
            else:
                loss = criterion(outputs, y.float())
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # ------- 验证 -------
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                outputs = model(X)
                if task == "class":
                    y = y.long()
                    loss = criterion(outputs, y)
                else:
                    loss = criterion(outputs, y.float())

                val_loss += loss.item()

                if task == "class":
                    _, preds = torch.max(outputs, 1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)

        avg_val_loss = val_loss / len(val_loader)
        scheduler.step(avg_val_loss)

        if task == "class":
            acc = correct / total
            print(f"Epoch {epoch+1}/{num_epochs}, Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val Acc={acc:.4f}")
        else:
            print(f"Epoch {epoch+1}/{num_epochs}, Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")

    # ================== 测试集评估 ==================
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    preds_list, labels_list = [], []
    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            if task == "class":
                y = y.long()
                loss = criterion(outputs, y)
            else:
                loss = criterion(outputs, y.float())

            test_loss += loss.item()

            if task == "class":
                _, preds = torch.max(outputs, 1)
                correct += (preds == y).sum().item()
                total += y.size(0)
            else:
                preds_list.extend(outputs.cpu().numpy())
                labels_list.extend(y.cpu().numpy())

    avg_test_loss = test_loss / len(test_loader)
    if task == "class":
        acc = correct / total
        print(f"\n[测试集结果] Loss={avg_test_loss:.4f}, Accuracy={acc:.4f}")
    else:
        preds = np.array(preds_list)
        labels = np.array(labels_list)
        mse = np.mean((preds - labels)**2)
        rmse = np.sqrt(mse)
        print(f"\n[测试集结果] Loss={avg_test_loss:.4f}, MSE={mse:.4f}, RMSE={rmse:.4f}")


# ================= 主程序 =================
def main():
    # ========== 读取数据 ==========
    df = pd.read_csv("combined_data.csv")

    # 去掉 C 相
    df = df.drop(columns=[col for col in df.columns if col.endswith("_C")])

    # 特征
    exclude_columns = ["tout" ,"Fault_phase", "Fault_pos", "LineLen"]
    feature_columns = [col for col in df.columns if col not in exclude_columns]
    X = df[feature_columns].values

    # 标准化特征
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 标签1: 分类 (fault_phase)
    fault_phase = df["Fault_phase"].fillna("no_fault").astype(str)
    le = LabelEncoder()
    y_class = le.fit_transform(fault_phase)

    # 标签2: 回归 (fault_pos/LineLen 归一化)
    line_length = df["LineLen"].iloc[0]
    y_reg = df["Fault_pos"].fillna(0).values / line_length

    # ========== 划分数据集 ==========
    # 先分 train(90%) 和 test(10%)
    X_trainval, X_test, y_class_trainval, y_class_test, y_reg_trainval, y_reg_test = \
        train_test_split(X, y_class, y_reg, test_size=0.1, random_state=42)

    # 再从 trainval 里切出 10% 做验证
    X_train, X_val, y_class_train, y_class_val, y_reg_train, y_reg_val = \
        train_test_split(X_trainval, y_class_trainval, y_reg_trainval, test_size=0.111, random_state=42)
        # 0.111 ≈ 0.1 / 0.9

    # 数据集和 DataLoader
    train_dataset_class = FaultDataset(X_train, y_class_train)
    val_dataset_class = FaultDataset(X_val, y_class_val)
    test_dataset_class = FaultDataset(X_test, y_class_test)

    train_dataset_reg = FaultDataset(X_train, y_reg_train)
    val_dataset_reg = FaultDataset(X_val, y_reg_val)
    test_dataset_reg = FaultDataset(X_test, y_reg_test)

    train_loader_class = DataLoader(train_dataset_class, batch_size=128, shuffle=True)
    val_loader_class = DataLoader(val_dataset_class, batch_size=128, shuffle=False)
    test_loader_class = DataLoader(test_dataset_class, batch_size=128, shuffle=False)

    train_loader_reg = DataLoader(train_dataset_reg, batch_size=128, shuffle=True)
    val_loader_reg = DataLoader(val_dataset_reg, batch_size=128, shuffle=False)
    test_loader_reg = DataLoader(test_dataset_reg, batch_size=128, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device)

    # ========== 训练 分类模型 ==========
    model_class = MLP(input_dim=X.shape[1], output_dim=len(le.classes_), task="class").to(device)
    print("\n==== 训练 fault_phase 分类模型 ====")
    train_model(model_class, train_loader_class, val_loader_class, test_loader_class, device, task="class", num_epochs=10)

    # ========== 训练 回归模型 ==========
    model_reg = MLP(input_dim=X.shape[1], task="reg").to(device)
    print("\n==== 训练 fault_pos 回归模型 ====")
    train_model(model_reg, train_loader_reg, val_loader_reg, test_loader_reg, device, task="reg", num_epochs=10)


if __name__ == "__main__":
    main()


