# 古典密码算法与 Python 实现参考

在脚本里推荐使用下面的 **英文词频打分函数** 来从暴力枚举结果中挑出最像英文原文的候选：

```python
COMMON_WORDS = set("""the of and to in a is that for it as was with be by on not he i this are or his from at which but have an had they you were their one all we can her has there been if more when will would who so no out up said what its about than into them can only time new some could these two may then do first any my now such like our over man me even most made after also did many before must through back years where much your way well down should because each just those people mr how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three""".split())

def score_text(text: str) -> int:
    words = text.split()
    hits = sum(1 for w in words if w in COMMON_WORDS)
    return hits * 10 + (len(text) - sum(text.count(c) for c in 'qxz'))

def clean(s: str) -> str:
    import string
    return ''.join(c for c in s.lower() if c in string.ascii_lowercase)
```

注意：把密文清洗成无空格小写字母串后解密，得到的是**无空格连续字母串**，此时可用常见单词的子串包含（`word in plain`）打分：
```python
def score_substring(plain: str) -> int:
    words = sorted(COMMON_WORDS, key=len, reverse=True)
    return sum(1 for w in words if len(w) >= 3 and w in plain)
```

## 1. 凯撒密码 Caesar
- 关系：`c = (p + shift) % 26`，解密 `p = (c - shift) % 26`。
- 未知 shift：枚举 `0..25`，每个结果加空格（或直接算子串得分）后用打分函数排序。

## 2. 维吉尼亚密码 Vigenere
- 已知密钥 `key`（小写字母）：第 `i` 个字母位移量为 `ord(key[i % len(key)]) - 97`，解密时减去该位移。
- 未知密钥：
  - 重合指数 `IC = sum(n*(n-1) for n in 字母频数) / (N*(N-1))`；英文原文约 0.066，维吉尼亚多表替换常低于 0.05，且**密钥长度越长密文越接近随机**。把密文按步长 `k` 分组分别算各组 IC 的平均值，平均 IC 接近 0.06 的 `k` 即为候选密钥长度。
  - 密钥长度较小时（如 2~6 位）或对每个分组独立求移位：对每个位置 `j` 分组，枚举位移 0..25，用英文字母频率（`etaoinshrdlcumwfgypbvkjxqz` 高频字母对应密文偏移）或整体英文词打分选该列最佳移位，拼出密钥再整体解密。

## 3. 仿射密码 Affine
- 加密 `c = (a*p + b) % 26`，合法 `a` 满足 `gcd(a, 26) == 1`（常见值：`3,5,7,9,11,15,17,19,21,23,25`）。
- 解密：先求逆元 `a_inv = pow(a, -1, 26)`（Python 3.8+ 内置支持），再算 `p = a_inv * (c - b) % 26`。
- 未知参数时枚举 12 个合法 `a` × 26 个 `b`，用打分函数选最优。

## 4. 栅栏密码 Rail Fence（转置，不改变字母）
- 密文字母频率与原文完全一致，IC 接近英文（约 0.06）。
- 已知栏数 `rails` 解密代码骨架：
```python
def rail_decrypt(cipher: str, rails: int) -> str:
    n = len(cipher)
    pattern = []
    r, step = 0, 1
    for _ in range(n):
        pattern.append(r)
        if r == 0: step = 1
        elif r == rails - 1: step = -1
        r += step
    counts = [pattern.count(i) for i in range(rails)]
    lines = []
    start = 0
    for cnt in counts:
        lines.append(cipher[start:start+cnt])
        start += cnt
    out = [''] * n
    for rr in range(rails):
        chars = lines[rr]
        idx = 0
        for pos, pat_r in enumerate(pattern):
            if pat_r == rr:
                out[pos] = chars[idx]
                idx += 1
    return ''.join(out)
```
- 未知栏数：枚举 `rails` 从 2 到 10，选英文打分最高者。

## 5. Atbash 与简单替换
- Atbash（字母表首尾对称互换）：`p = chr(ord('z') - (ord(c) - ord('a')))`。
- 通用单表替换：统计密文字母频率，对照英文频率序列 `etaoinshrdlcumwfgypbvkjxqz` 做初始映射，再把映射两两交换以最大化常见单词匹配数。
