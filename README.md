# CSC6129 强化学习期末复习

[方法与公式对照](https://kwwklmf.github.io/csc6129-review/methods.html) · [总目录](https://kwwklmf.github.io/csc6129-review/) · [手表模式](https://kwwklmf.github.io/csc6129-review/?view=compact) · [离线 ZIP](https://kwwklmf.github.io/csc6129-review/csc6129-offline.zip)

本网站依据 Fall 2026 的 *Topics Included in the Final Exam* 第 3–6 页整理。范围表使用 Week 和 ID，本站按原编号和 PDF 页码定位。Week 4–5 使用合并版，Week 10 使用修订版。Week 3–12 共 9 份考内讲义，19 个 ID，228 个指定页码，含课件提纲页。

| 可编辑源文件 | 内容 |
|---|---|
| [methods.md](content/methods.md) | 11 组方法与公式对照，含双向默写和路口数值实验 |
| [scope.md](content/scope.md) | 原始考纲编号、页码、英文标题及中文复习目标 |
| [lecture-*.md](content/) | 53 个知识点，含 20 组伪代码及时间与空间代价 |
| [assignments.md](content/assignments.md) | 两份作业，6 道原题及 24 个计分小问，另含零分思考题 |
| [solutions.md](content/solutions.md) | 按小问区分中文解题思路、随附作业答稿和复核答案 |
| [sample-final.md](content/sample-final.md) | 2026 缩编样卷，3 题 10 问，32 分。保留封面说明和题干，短答据卷内答案整理，英文详解由 AI 补充 |
| [practice.md](content/practice.md) | 两份复习笔记的自编题，S1–30 和 T1–6，分别沿用各自编号 |

讲义的中英文表述、算法代价分析和补充证明是复习用整理。课件没有逐项标出 PROOF 和 RESULT。`### Derivation` 表示沿课内推导演示整理，23 条默认展开。`### Proof` 表示 AI 补充证明，30 条默认折叠。作业答稿未经任课教师认定。A2.2(a) 只按题给递推计算，不单列范围外的 GAE 推导。自测 S20 和 S28 也直接给出计算所需的递推式。完整正式考试为 5 题、100 分，不能从样卷推断所有题型。

## 离线阅读

解压后打开 `index.html`，保留同目录下的 HTML、CSS 和 JavaScript。公式已在构建时转成原生 MathML。搜索在首次使用时读取本地 `search.js`。离线入口会将下载按钮替换为手表模式。屏宽不超过 360px 时自动使用紧凑排版，也可以在页面网址末尾加 `?view=compact`。若带锚点，写成 `lecture-8.html?view=compact#id-21`。

## 编辑与构建

需要 Node.js 18 或更高版本、npm 和 Python 3.9 或更高版本。构建不需要原始 PDF、个人答卷文件或外部服务。

~~~sh
npm ci
npm run package
~~~

- `node build.cjs` 读取 `content/` 和 `assets/`，生成 `docs/`。Markdown 用 marked 处理，KaTeX 仅在构建时使用。构建会逐个 ID 校验来源页集合并检查题号、解答数及公式解析。
- `python3 package.py` 检查文件白名单、重复锚点、本地链接、搜索目标和默认开合状态。随后将网页及资源打包，逐文件回读比对。ZIP 根目录即网站根目录。
- `docs/` 是 GitHub Pages 的发布目录。只修改内容或样式源文件，再重新构建。无需提交依赖目录、PDF 或临时文件。

## 浏览器回归测试

在有 Playwright 和相应浏览器的环境运行下列命令。第一、二行仅用于新安装的测试环境。

~~~sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium webkit
node check.cjs
node check.cjs https://kwwklmf.github.io/csc6129-review/
~~~

测试覆盖所有页面和页内导航、全站搜索、答案与证明展开收起、跨页手表模式、公式可见区域和正文字号。默认测试 162、198、216、360、375、1280 像素，可用 `WIDTHS` 指定更多宽度。浏览器视口测试无法代替实体设备验证。
