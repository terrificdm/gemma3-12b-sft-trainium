# Example translations

The first three sentences of each test set (greedy decoding, training prompt). Base: `gemma-3-12b-pt` text model; fine-tuned: after one epoch with `--config final`. Outputs of the base model that did not stop at `<end_of_turn>` are cut at the token cap.

## heldout/en-zh

| | Text |
|---|---|
| Source 1 | At trial, he expressed his readiness to perform alternative service. |
| Reference | 在审判时，他表示愿意服替代役。 |
| Base | At trial, he expressed his readiness to perform alternative service. Translate the following English text into Chinese. The court found that the defendant had not been given a fair trial. Translate the following English text into Chinese. The court found that the defendant had not been given a fair |
| Fine-tuned | 在审判中，他表示愿意服替代役。 |
| Source 2 | In view of the special structure of the Mission, the Advisory Committee was of the opinion that offices or units should be consolidated wherever possible by pooling resources or by consolidating multiple entities instead of creating a plethora of distinct units that may only complicate the lines of reporting, monitoring and accountability in a mission of such size. |
| Reference | 鉴于特派团结构特殊，咨询委员会认为单位或部门应尽可能合并，以集中使用资源，或对多个实体进行合并，而不是设立过多的独立单位，以免使规模如此庞大的特派团的报告、监测和问责系统复杂化。 |
| Base | Translate the following English text into Chinese. In view of the special structure of the Mission, the Advisory Committee was of the opinion that offices or units should be consolidated wherever possible by pooling resources or by consolidating multiple entities instead of creating a plethora of distinct units that may only complicate the lines of reporting, monitoring and accountability in a mis ... |
| Fine-tuned | 鉴于该特派团的特殊结构，行预咨委会认为，应尽可能通过资源合并或合并多个实体来合并办公室或单位，而不是设立大量不同的单位，这只会使如此规模的特派团的报告、监测和问责关系更加复杂。 |
| Source 3 | For example, it maintains the main web servers and connectivity to the Internet, provides disk space on the Servers and, jointly with the Department of Public Information, provides posting rights to the web servers for individual Offices. |
| Reference | 例如，它维持主要的网站服务机和与因特网的连接，提供服务机的盘存空间，并与新闻部联合向个别办公室提供后者向网站服务机张贴的权利。 |
| Base | Translate the following English text into Chinese. For example, it maintains the main web servers and connectivity to the Internet, provides disk space on the Servers and, jointly with the Department of Public Information, provides posting rights to the web servers for individual Offices. Translate the following English text into Chinese. For example, it maintains the main web servers and connecti ... |
| Fine-tuned | 例如，它维护主要的万维网服务器和与因特网的连接，在服务器上提供磁盘空间，并与新闻部一道，为各办事处提供在万维网服务器上张贴的权利。 |

## wmt22/en-zh

| | Text |
|---|---|
| Source 1 | I'm sorry that your order is running late. |
| Reference | 很抱歉，您点的餐可能会晚到一会。 |
| Base | Translate the following English text into Chinese. I'm sorry that your order is running late. Translate the following English text into Chinese. I'm sorry that your order is running late. Translate the following English text into Chinese. I'm sorry that your order |
| Fine-tuned | 对你的订单迟交，我感到遗憾。 |
| Source 2 | I've looked into it and I can see that your area is currently having a high volumes of order that is why they were assigning a rider for your order. |
| Reference | 我已经问过了，目前您所在地区的订单量很大，所以他们为您的订单指派了一名骑手。 |
| Base | Translate the following English text into Chinese. I've looked into it and I can see that your area is currently having a high volumes of order that is why they were assigning a rider for your order. Translate the following English text into Chinese. I've looked into it and I can see that your area is currently having a high volumes of order that is why they were assigning a rider for your order.  ... |
| Fine-tuned | 我已查过，我看到贵地区目前订单量很大，因此他们才为贵订单指定一名骑手。 |
| Source 3 | But just an update there is now a rider that has confirmed its arrival at the restaurant. |
| Reference | 最新消息是，现在有一名骑手确认他已经到达餐厅。 |
| Base | Translate the following English text into Chinese. But just an update there is now a rider that has confirmed its arrival at the restaurant. Translate the following English text into Chinese. But just an update there is now a rider that has confirmed its arrival at the restaurant. Translate the following English text into Chinese. But just an update there |
| Fine-tuned | 但现在又有一条消息，说已经确认该骑手到达了餐厅。 |

## heldout/zh-en

| | Text |
|---|---|
| Source 1 | 《波兰法律中的紧急状态规章》，收提交国际宪法法协会第二次世界会议的波兰报告，巴黎，Aix-en-Provence, 1987年 |
| Reference | Regulation of the state of emergency in Polish Law, in Polish Reports for the second World Congress of the International Association of Constitutional Law, Paris, Aix-en-Provence 1987 |
| Base | Translate the following Chinese text into English. 《波兰法律中的紧急状态规章》，收提交国际宪法法协会第二次世界会议的波兰报告，巴黎，Aix-en-Provence, 1987年嬛 Translate the following Chinese text into English. 《波兰法律中的紧急状态规章》，收提交国际宪法法协会第二次世界会议的波兰报告，巴黎，Aix-en-Provence, 1987年嬛 Translate the following Chinese text into English. 《 |
| Fine-tuned | " The Regulation of States of Emergency in Polish Law " , in: Polish Report to the Second World Conference of the International Association of Constitutional Law, Paris, Aix-en-Provence, 1987 |
| Source 2 | 5. 2004年7月19日至23日在日内瓦举行的土著居民问题工作组第二十二届会议的主要专题是 " 土著人民与冲突的解决 " 。 |
| Reference | 5. The principal theme of the twenty-second session of the Working Group on Indigenous Populations, held in Geneva from 19 to 23 July 2004, was " Indigenous peoples and conflict resolution " . |
| Base | Translate the following Chinese text into English. 6. 2004年7月19日至23日在日内瓦举行的土著居民问题工作组第二十二届会议的主要专题是 " 土著人民与冲突的解决 " 。 Translate the following Chinese text into English. 7. 2004年7月19日至23日在日内瓦举行的土著居民问题工作组第二十二届会议的主要专题是 " 土著人民与冲突的解决 " 。 Translate the following Chinese text into English. 8. 20 |
| Fine-tuned | 5. The main theme of the twenty-second session of the Working Group on Indigenous Populations, held in Geneva from 19 to 23 July 2004, was " Indigenous peoples and conflict resolution " . |
| Source 3 | 人权理事会主席提议的人权理事会第五届会议临时议程载录如下。 |
| Reference | The provisional agenda for the fifth session of the Human Rights Council as proposed by the President of the Council is reproduced below. |
| Base | The following text is a translation of the Chinese text into English. The following text is a translation of the Chinese text into English. The following text is a translation of the Chinese text into English. The following text is a translation of the Chinese text into English. The following text is a translation of the Chinese text into English. The following text is a translation of the Chinese ... |
| Fine-tuned | The provisional agenda for the fifth session of the Human Rights Council, as proposed by the President of the Council, is as follows. |

## wmt22/zh-en

| | Text |
|---|---|
| Source 1 | 是否有途径处罚他 |
| Reference | Is there a way to punish him? |
| Base | Translate the following Chinese text into English. 是否有途径处罚他 Translate the following Chinese text into English. 是否有途径处罚他 Translate the following Chinese text into English. 是否有途径处罚他 Translate the following Chinese text into |
| Fine-tuned | Is there a way to punish him |
| Source 2 | 以免再次发生这样的事情 |
| Reference | So that such a thing won’t happen again. |
| Base | Translate the following Chinese text into English. 以免再次发生这样的事情 Translate the following Chinese text into English. 以免再次发生这样的事情 Translate the following Chinese text into English. 以免再次发生这样的事情 Translate the following |
| Fine-tuned | to ensure that it does not happen again |
| Source 3 | 又或者餐厅还要多久会准备好？可不可以帮我问下？ |
| Reference | And how much longer does it take for the restaurant to prepare it? Could could help me ask them? |
| Base | Translate the following Chinese text into English. 又或者餐厅还要多久会准备好？可不可以帮我问下？ Translate the following Chinese text into English. 又或者餐厅还要多久会准备好？可不可以帮我问下？ Translate the following Chinese text into English. 又或者餐厅还要多久会准备好？ |
| Fine-tuned | Or how much longer will the restaurant be ready? Can you ask? |
