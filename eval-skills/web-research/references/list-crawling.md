# 子指南：网页翻页与批量统计（按栏目/时间段计数必读）

## 核心原则（先看这几条能省 80% 时间）
1. **先看分页总数再决定策略**：解析分页区（如 `wp_paging` 或页面底部）的总记录数/总页数（如 `all_pages`、尾页链接 `list136.htm` 中的 136）和每页条数。若总页数很大而目标时间段较久，**不要从第 1 页一页页傻翻**，用下面的**二分跳页定位日期边界**。
2. **去重必须按文章 URL（href），绝不能按日期去重**：同一天经常发布多条通知，按日期 `set()` 去重会把多条算成 1 条导致答案偏小。
3. **实时无缓冲运行 + 每页写检查点**：运行用 `python -u 脚本.py`，**不要用 `> out.txt` 重定向**（管道缓冲会让脚本被结束时连一行输出都看不到）；脚本里每抓完一页立即打印该页日期范围并把已累计结果写入 `.json` 检查点文件 flush。请求头带 `Referer`（填列表页 URL 或上级栏目页），单次 socket 超时设 `timeout=12`（快速失败重试，避免一次卡死挂 30 秒以上）。

## 1. 找准栏目入口（禁止猜拼音缩写和暴力枚举 ID）
1. 用 `web_fetch` 抓官网首页，看【栏目“更多”列表入口】（`web_fetch` 会自动附带链接紧邻上文栏目名）；或用 Python 下载首页 HTML，用 `html.find(栏目全名)` 定位后打印其后 4000 字符内所有 `href`（正则兼容单双引号 `href\s*=\s*["\']([^"\']+)["\']`）。
2. **防同名旧栏目**：进列表页先看 `<title>` 和第 1 页日期。若第 1 页最新日期比官网首页近期文章早很多，说明进了同名归档旧栏目，立刻回首页找当前活跃的同名入口。第 1 页抓 `list.htm`（不盲抓 `list1.htm`），后续页以页面真实“下一页/尾页” `href`（如 `list2.htm`）为准。

## 2. 通用 Python 模板（二分跳页 + 边界缓冲页 + 按 URL 去重 + 检查点）
直接以这份模板为基础修改栏目地址和起止日期即可（若分页结构不是 `listN.htm`，从第 1 页“下一页” `href` 推导真实分页格式）：

```python
import re, time, json, urllib.request

BASE = '栏目列表页目录URL/'   # 例如以 /cs/xxx/ 结尾，不含 list.htm
LIST_URL = BASE + 'list.htm'
START, END = 'YYYY-MM-DD', 'YYYY-MM-DD'

def fetch(url):
    ref = LIST_URL
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Referer': ref, 'Connection': 'close'})
    last = None
    for i in range(3):
        try:
            with urllib.request.urlopen(req, timeout=12) as r:
                raw = r.read()
            try: return raw.decode('utf-8')
            except UnicodeDecodeError: return raw.decode('gb18030', errors='replace')
        except Exception as e:
            last = e
            time.sleep(1 + i)
    raise RuntimeError(f'fetch failed {url}: {last}')  # 失败必须报错，绝不把失败页当0条

def parse(html):
    m = re.search(r'all_pages[^>]*>\s*(\d+)', html) or re.search(r'/list(\d+)\.htm"[^>]*>\s*<span>[^<]*尾页', html)
    mp = int(m.group(1)) if m else 1
    page_map = {}
    for li in re.findall(r'<li[^>]*>([\s\S]*?)</li>', html):
        dm = re.search(r'(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})', li)
        hm = re.search(r'href\s*=\s*["\']([^"\']*page\.htm[^"\']*)["\']', li)
        if dm and hm:
            d = f'{int(dm.group(1)):04d}-{int(dm.group(2)):02d}-{int(dm.group(3)):02d}'
            page_map[hm.group(1)] = d   # 按 URL 去重！
    ds = sorted(page_map.values(), reverse=True)
    return mp, ds, page_map

def purl(p):
    return LIST_URL if p == 1 else BASE + f'list{p}.htm'

mp, d1, _ = parse(fetch(LIST_URL))
print('total_pages=', mp, 'page1 dates:', d1[0] if d1 else None, '..', d1[-1] if d1 else None, flush=True)
found = {}

if mp <= 15:
    for p in range(1, mp + 1):
        _, ds, pm = parse(fetch(purl(p)))
        found.update(pm)
        print(f'page {p}: n={len(pm)} max={max(ds) if ds else None} min={min(ds) if ds else None}', flush=True)
        json.dump(found, open('ckpt.json', 'w', encoding='utf-8'), ensure_ascii=False)
        if ds and max(ds) < START:
            break
        time.sleep(0.2)
else:
    # 二分找第一个 max_date <= END 的页
    lo, hi = 1, mp
    while lo < hi:
        mid = (lo + hi) // 2
        _, ds, _ = parse(fetch(purl(mid)))
        print(f'probe {mid}: max={max(ds)} min={min(ds)}', flush=True)
        if ds and max(ds) <= END: hi = mid
        else: lo = mid + 1
    first_p = lo
    # 二分找最后一个 min_date >= START 的页
    lo, hi = first_p, mp
    while lo < hi:
        mid = (lo + hi + 1) // 2
        _, ds, _ = parse(fetch(purl(mid)))
        print(f'probe2 {mid}: max={max(ds)} min={min(ds)}', flush=True)
        if ds and min(ds) >= START: lo = mid
        else: hi = mid - 1
    last_p = lo
    print(f'target pages bracket: {first_p}..{last_p} (fetch with +-1 buffer)', flush=True)
    for p in range(max(1, first_p - 1), min(mp, last_p + 1) + 1):
        _, ds, pm = parse(fetch(purl(p)))
        found.update(pm)
        print(f'fetch p={p} n={len(pm)}', flush=True)
        json.dump(found, open('ckpt.json', 'w', encoding='utf-8'), ensure_ascii=False)
        time.sleep(0.2)

ans = sorted(d for d in found.values() if START <= d <= END)
print('ANSWER_COUNT =', len(ans), flush=True)
print('boundary samples:', ans[:5], ans[-5:], flush=True)
```

## 3. 提交前自检与兜底
- 核对打印出的边界样本确实贴近起止日期（或已确认区间外一页的日期越过边界）。确认无误后用 `submit_answer`（或直接输出整数，按题干格式要求）提交数字。
- 若二分探查发现日期不是严格降序排列（探查页日期忽大忽小），退化为全分页遍历（用检查点文件记录已抓页码，中断后可续跑），不要死磕二分结果。
