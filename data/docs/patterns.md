# 算法模式手册

## Hash Map：两数之和 (Two Sum)

用 `seen[value] = index` 记录已经遍历过的值，对每个 `x` 检查 `target - x` 是否出现过。时间复杂度 O(n)，空间 O(n)。注意先查后存，避免同一个下标被用两次。

```python
def two_sum(nums, target):
    seen = {}
    for i, x in enumerate(nums):
        if target - x in seen:
            return [seen[target - x], i]
        seen[x] = i
```

## Sliding Window：最长无重复子串 (Longest Substring Without Repeating Characters)

维护 `[left, right]` 窗口和每个字符最后出现的位置。遇到重复字符时，把 `left` 跳到 `last[ch] + 1`，但不要回退（`max(left, last[ch] + 1)`）。时间复杂度 O(n)。

```python
def length_of_longest_substring(s):
    last, left, best = {}, 0, 0
    for right, ch in enumerate(s):
        if ch in last and last[ch] >= left:
            left = last[ch] + 1
        last[ch] = right
        best = max(best, right - left + 1)
    return best
```

## Sliding Window：最小覆盖子串 (Minimum Window Substring)

用 `Counter(t)` 记录需求，`missing` 表示还缺多少个字符。右指针扩张，当 `missing == 0` 时收缩左指针，记录最短窗口。注意 `need[ch]` 可以为负数，表示窗口内该字符有富余。

## Two Pointers：接雨水 (Trapping Rain Water)

左右指针分别维护 `left_max` 和 `right_max`。每次移动较矮的一侧：若当前高度低于该侧历史最大值，就能接 `max - height` 的水。时间复杂度 O(n)，空间 O(1)。

```python
def trap(height):
    left, right = 0, len(height) - 1
    left_max = right_max = water = 0
    while left < right:
        if height[left] < height[right]:
            left_max = max(left_max, height[left])
            water += left_max - height[left]
            left += 1
        else:
            right_max = max(right_max, height[right])
            water += right_max - height[right]
            right -= 1
    return water
```

## Merge Intervals：排序 + 合并区间

先按起点排序，再线性扫描。判断是否重叠时使用 `start <= last_end`，这样相接（touching）的区间 `[1,4]` 与 `[4,5]` 也会被合并。Merge intervals 的隐藏测试经常检查这一点。合并后的终点取 `max(last_end, end)`。

## Top K Frequent：堆与计数

先用 `Counter` 统计频率，再按 `(-frequency, value)` 排序取前 k 个。若要求 O(n log k)，可用大小为 k 的最小堆，堆的比较键为 `(frequency, -value)`，这样频率相同的时候值大的先被弹出。

## Stack：有效括号 (Valid Parentheses)

遇到左括号入栈，遇到右括号检查栈顶是否为对应左括号。最后栈必须为空。空字符串视为有效。

## Dynamic Programming：零钱兑换 (Coin Change)

`dp[x]` 表示凑成金额 x 的最少硬币数，`dp[0] = 0`，其余初始化为无穷大。对每个金额枚举硬币：`dp[x] = min(dp[x], dp[x - coin] + 1)`。不能用贪心，因为面额不一定是规范的（例如 `[186, 419, 83, 408]`）。