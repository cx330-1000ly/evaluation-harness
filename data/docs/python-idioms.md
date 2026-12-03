# Python 常用写法

## Counter 计数

`collections.Counter` 可以直接统计频率，`most_common(k)` 按频率降序返回，但频率相同时顺序不保证。若题目要求并列时按值排序，请显式使用 `sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))`。

## 排序的复合键

Python 的 `sorted` 是稳定排序。需要“频率降序、值升序”时使用 `key=lambda item: (-item[1], item[0])`。不要对字符串或混合类型使用默认排序，容易出错。

## 无穷大

求最小值时使用 `float("inf")` 初始化 DP 数组；比较后如果仍为无穷大，说明无解，返回 -1。也可以用 `amount + 1` 作为哨兵。

## 列表与浅拷贝

`merged = [ordered[0]]` 只是把第一个内层列表的引用放进去，后续修改 `merged[-1][1]` 会改动原数据。若不希望修改输入，先做 `[list(item) for item in intervals]` 深一层拷贝。

## 字符串切片

`s[left:right + 1]` 包含右端点。滑窗记录长度时用 `right - left + 1`，不要漏掉加一。

## 集合去重的陷阱

`len(set(s))` 计算的是不同字符的数量，不是最长连续无重复子串的长度。子串必须连续，必须用滑动窗口。