# 六人环境搭建与 PR 指南

本指南面向 Windows 10/11，供除主负责人外的六名成员使用。所有人必须使用同一套版本，完成本机环境验收后，通过个人分支和 Pull Request 提交环境记录。

## 一、最终验收标准

每个人完成后必须得到以下结果：

```text
Java：17.x
Python：3.11.x
PySpark：3.5.1
GraphFrames：可用
smoke test：通过 5 / 5
Facebook：4,039 个节点 / 88,234 条边
```

只完成安装、没有跑出以上结果，不算环境验收通过。

## 二、安装固定版本

| 软件 | 固定版本 |
|---|---|
| JDK | 17 |
| Python | 3.11.9 |
| PySpark | 3.5.1 |
| GraphFrames | 0.8.3-spark3.5-s_2.12 |
| Hadoop winutils | 3.3.5 |
| Git | 较新版本即可 |
| VS Code | 较新版本即可 |

不要自行升级 Java、Python 或 PySpark。七个人版本不同会导致完全不同的报错。

## 三、接受 GitHub 邀请

1. 登录自己的 GitHub 账号。
2. 打开邀请邮件或 GitHub 通知。
3. 接受 `bml-yk/bigdata` 仓库邀请。
4. 打开仓库页面，确认能看到代码和 Issues：

<https://github.com/bml-yk/bigdata>

如果没有权限，先联系仓库负责人，不要继续后面的步骤。

## 四、安装基础软件

### 1. 安装 Git

安装后在 PowerShell 中验证：

```powershell
git --version
```

### 2. 安装 JDK 17

安装 JDK 17，并确认 Java 所在目录。常见路径例如：

```text
C:\Program Files\Java\jdk-17
```

验证：

```powershell
java -version
```

输出必须包含 `17`。

### 3. 安装 Python 3.11

安装 Python 3.11.9。安装时建议勾选：

```text
Add python.exe to PATH
```

验证：

```powershell
python --version
py -3.11 --version
```

如果 `python --version` 不是 3.11，不要继续使用它。后面创建虚拟环境时，必须显式使用 Python 3.11，例如：

```powershell
py -3.11 -m venv .venv
```

### 4. 安装 VS Code

安装后只需要能够打开项目文件夹和 PowerShell 终端。

## 五、配置环境变量

把下面的 JDK 路径替换成自己的实际路径：

```powershell
setx JAVA_HOME "C:\Program Files\Java\jdk-17"
setx HADOOP_HOME "C:\hadoop"
```

关闭当前 PowerShell，再重新打开，使环境变量生效。

验证：

```powershell
echo $env:JAVA_HOME
echo $env:HADOOP_HOME
```

## 六、克隆仓库并建立个人分支

建议把仓库放在不含中文和空格的路径，例如 `C:\bigdata`：

```powershell
cd C:\
git clone https://github.com/bml-yk/bigdata.git
cd bigdata
```

先同步最新的 `main`：

```powershell
git switch main
git pull origin main
```

创建个人环境分支，把用户名替换成自己的 GitHub 用户名：

```powershell
git switch -c env/你的GitHub用户名
```

例如：

```powershell
git switch -c env/hxp20051018
```

验证当前分支：

```powershell
git branch --show-current
```

不要直接在 `main` 上修改和提交。

## 七、创建 Python 虚拟环境

在项目根目录执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe --version
```

第二条命令必须输出 Python 3.11。

升级 pip 并安装依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

安装完成后验证：

```powershell
.\.venv\Scripts\python.exe -m pip show pyspark
```

版本必须是 `3.5.1`。

之后所有 Python 命令都使用：

```text
.\.venv\Scripts\python.exe
```

不要使用系统默认的 `python`。

## 八、配置 Hadoop winutils

在 Windows 中创建：

```text
C:\hadoop\bin
```

把以下两个文件放入该目录：

```text
winutils.exe
hadoop.dll
```

下载目录：

<https://github.com/cdarlint/winutils/tree/master/hadoop-3.3.5/bin>

验证：

```powershell
Test-Path C:\hadoop\bin\winutils.exe
Test-Path C:\hadoop\bin\hadoop.dll
```

两条命令都必须输出 `True`。

`hadoop.dll` 不能省略，只放 `winutils.exe` 仍可能无法写 parquet。

## 九、确认 GraphFrames

GraphFrames 已经随仓库提供，不需要重新下载：

```text
lib/graphframes-0.8.3-spark3.5-s_2.12.jar
vendor/graphframes/
```

确认文件存在：

```powershell
Test-Path .\lib\graphframes-0.8.3-spark3.5-s_2.12.jar
Test-Path .\vendor\graphframes\__init__.py
```

同样必须输出两个 `True`。

不要从 Maven Central 下载同名 jar，该制品位于 Spark Packages 仓库。

## 十、运行正式环境验收

执行：

```powershell
.\.venv\Scripts\python.exe .\src\00_smoke_test.py
```

必须看到：

```text
通过 5 / 5
```

末尾如果出现：

```text
ShutdownHookManager: Exception while deleting Spark temp dir
```

这是 Windows 暂时未释放 Spark 临时文件句柄导致的提示，不影响计算结果。只要前面显示 `通过 5 / 5`，就可以继续。

## 十一、运行 Facebook 数据验收

下载并清洗 Facebook 数据：

```powershell
.\.venv\Scripts\python.exe .\src\download_data.py --dataset facebook
.\.venv\Scripts\python.exe .\src\01_load.py --dataset facebook
```

必须得到：

```text
节点数：4,039
边数：88,234
```

这两个数字不一致时，不要继续提交验收结果。

## 十二、创建个人环境记录

在项目中创建：

```text
docs/环境记录/<你的GitHub用户名>.md
```

例如：

```powershell
New-Item -ItemType Directory -Path .\docs\环境记录 -Force
New-Item -ItemType File -Path .\docs\环境记录\你的GitHub用户名.md
```

填写以下内容：

```markdown
# 环境验收记录：GitHub用户名

## 机器环境

| 项目 | 实测值 |
|---|---|
| 操作系统 |  |
| 内存 |  |
| JDK |  |
| Python |  |
| PySpark |  |
| GraphFrames |  |
| Hadoop winutils |  |

## 验收结果

- smoke test：通过 5 / 5
- Facebook 节点数：4039
- Facebook 边数：88234

## 执行命令

记录自己实际执行的验收命令。

## 遇到的问题

记录报错、原因和解决办法；没有则写“无”。
```

不要提交 `.venv`、`data`、Spark 临时文件、`winutils.exe` 或 `hadoop.dll`。

## 十三、提交个人分支

先检查是否混入了数据或虚拟环境：

```powershell
git status
```

正常情况下只应看到个人环境记录文件和必要时修改的环境文档。

提交：

```powershell
git add "docs/环境记录/你的GitHub用户名.md"
git commit -m "docs: 添加个人环境验收记录"
git push -u origin env/你的GitHub用户名
```

不要执行：

```text
git add -f data/
git add .venv/
git push origin main
```

## 十四、在 GitHub 创建 Pull Request

推送后打开：

<https://github.com/bml-yk/bigdata/pulls>

操作步骤：

1. 点击 `New pull request`。
2. `base` 选择 `main`。
3. `compare` 选择 `env/你的GitHub用户名`。
4. 检查 Files changed，只应该包含自己的环境记录。
5. 点击 `Create pull request`。

标题建议：

```text
docs: 添加 <GitHub用户名> 环境验收记录
```

描述填写：

```markdown
## 完成内容

- 安装 JDK 17、Python 3.11、PySpark 3.5.1
- 配置 winutils 和 GraphFrames
- 完成环境与 Facebook 数据验收

## 验收结果

- smoke test：通过 5 / 5
- Facebook：4,039 节点 / 88,234 边

## 遇到问题

- 无
```

截图可以直接拖到 PR 评论中，不需要提交到仓库。

## 十五、审核与合并

1. 在 PR 右侧选择审核人，一般选择 1 号。
2. 等待至少 1 人批准。
3. 审核意见处理完成后，使用 `Squash and merge`。
4. 合并后删除个人环境分支。
5. 不要绕过分支保护直接推送到 `main`。

PR 作者不能批准自己的 PR。PR 合并后，下个任务重新从最新 `main` 创建分支。

## 十六、常见错误

| 报错或现象 | 原因 | 处理 |
|---|---|---|
| `python` 是 3.13/3.14 | 使用了系统 Python | 重新用 `py -3.11` 创建 `.venv` |
| `No module named pyspark` | 使用了错误解释器 | 使用 `.\.venv\Scripts\python.exe` |
| 找不到 JDK | `JAVA_HOME` 错误 | 修正 `JAVA_HOME` 后重开终端 |
| `HADOOP_HOME and hadoop.home.dir are unset` | 未配置 Hadoop | 设置 `HADOOP_HOME=C:\hadoop` |
| `UnsatisfiedLinkError` | 缺 `hadoop.dll` | 补齐两个 winutils 文件 |
| `ClassNotFound: org.graphframes` | jar 未加载 | 确认 `lib/` 下 jar 存在 |
| `No module named graphframes` | Python 包未加载 | 确认 `vendor/graphframes/` 存在 |
| push 到 main 被拒绝 | main 有分支保护 | 推到 `env/<用户名>` 并发 PR |
| Spark 退出时删除临时目录失败 | Windows 文件句柄未释放 | 不影响结果，可以忽略 |

## 十七、完成后的汇报格式

在环境验收 Issue 或群里回复：

```text
GitHub用户名：
操作系统：
Java：17.x
Python：3.11.x
PySpark：3.5.1
GraphFrames：通过
smoke test：5 / 5
Facebook：4039 / 88234
PR 链接：
当前状态：通过 / 仍有问题
```

遇到问题时，同时提交：

1. 执行的完整命令；
2. 完整报错，不要只截最后一行；
3. Java、Python、PySpark 版本；
4. 当前分支；
5. 已尝试的解决方法。
