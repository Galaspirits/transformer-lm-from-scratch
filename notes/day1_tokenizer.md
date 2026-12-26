# Day 1：Tokenizer 自测 5 题

配套讲解：`day1_tokenizer_tutorial.md`（先读它，再合上教程自己写答案）。

## Q1. `CharTokenizer.fit` 做了什么？

`stoi` 和 `itos` 分别是什么？为什么需要两个字典？

我的答案：
1. fit：收集不同字符，排序并建立映射，还会设置不同字符的数量；
2. stoi：字符转换为数字，编码用；
3. itos：数字转换为字符，解码用。
4. 两个字典互为相反映射。

## Q2. `encode` 和 `decode` 的输入输出分别是什么？

为什么 `decode(encode(text)) == text` 能用来做 round-trip 测试？

我的答案：
1. encode(text) -> list[int] , 把文本转化为数字列表，编码；
2. decode（list[int]) -> str ， 把数字转换为文本，解码。
3. decode(encode(text)) == text 用来做round-trip测试是因这个等式得到了编码前后输出一致的结论，说明该情况是映射，没有丢信息。

## Q3. 为什么要把数据分成 train / val？

如果直接在训练集上评估，会掩盖什么问题？

我的答案：
1. train是训练集，用来计算loss并更新参数；
2. Val是验证集，不参与参数更新，只用来计算验证loss、检查泛化能力；
3. 如果直接在训练集上评估，会掩盖模型不能泛化的问题。

## Q4. 词表大小 65 意味着什么？

如果语料里有中文、emoji、生僻字，词表会怎样？char-level 的局限是什么？

我的答案：
1. 词表大小65意味着词表有65个不同字符；
2. 如果语料里有中文、emoji、生僻字，词表的容量会增大；
3. char-level里的每个token只是一个字符，携带的语义信息少，模型要自己从字符中学出单词。

## Q5. char-level tokenizer 和 BPE tokenizer 的优缺点？

为什么小项目先用 char-level？什么时候应该换 BPE？

我的答案：
1. char-level简单，词表小，但是序列长语义弱；
2. BPE序列短、子词复用；但需要训练tokenizer、词表更大；
3. 小项目先用char-level，规模上来或接预训练模型时换BPE。

---

### 自检

- [ ] 能不看代码说出 `fit / encode / decode / save / load` 各自做什么
- [ ] 能解释 `stoi` 和 `itos` 为什么互为反向映射
- [ ] 能解释 train/val 划分的作用
- [ ] 能说出 char-level 的 2 个优点和 2 个缺点
- [ ] 能解释为什么模型需要 tokenizer（模型只认识数字）

如果答不上来，回到 `tokenizer.py` 逐行读一遍，再合上文件重写一次。
