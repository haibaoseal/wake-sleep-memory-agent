"""Original bilingual questions and separately written meaning anchors.

Only prompts and ticket subjects enter the timed service. Answers and the
post-hoc encoder are independent of the checkpoint used for generation.
"""

ESSAYS = (
    (
        "How can a map show travel time rather than distance? Explain what the distorted shapes mean.",
        "Isochrones connect places reachable in the same time. Fast transport stretches reachable areas along busy lines. Equal distances on this map represent minutes under a particular departure schedule.",
    ),
    (
        "Why can a small change in a concert hall make the same violin sound different?",
        "The room adds reflected copies to the direct sound. Surfaces absorb different frequencies. Arrival delays and reverberation alter perceived tone and clarity even for a fixed source.",
    ),
    (
        "Explain the tradeoffs between a neighborhood repair cafe and buying replacements.",
        "Sharing tools and repair skills extends product life and avoids waste. Volunteer time, replacement parts, reliability and the replacement price determine which option is worthwhile.",
    ),
    (
        "Design a fair comparison of two watering schedules for a school garden.",
        "Random assignment of comparable plants, equal water volume, consistent soil and light and repeated growth measurements isolate the effect of watering frequency.",
    ),
    (
        "What makes a translation of a joke succeed across languages? Give an original example.",
        "Translating humor preserves the surprise and social context. Wordplay often relies on sounds with no equivalent, so an alternative pun can preserve the effect better than literal wording.",
    ),
    (
        "Why might a faster checkout lane leave customers waiting longer overall?",
        "Variable basket sizes, lane choice and queues spreading unevenly can leave cashiers idle while a slow transaction blocks others. Compare pooled and separate lines at equal arrival rates.",
    ),
    (
        "How do film editors signal that years have passed without showing a calendar?",
        "A montage can repeat a location with different seasons, clothing and ages. Matching an object across cuts and changing the soundtrack helps viewers infer elapsed time.",
    ),
    (
        "Explain what a museum could learn by displaying a replica next to an original.",
        "Visitors can handle a reproduction while a fragile artifact stays protected. Transparent labels and comparisons of wear, materials and fabrication show how authenticity and access differ.",
    ),
    (
        "Describe how to forecast demand for a new bus route without a year of ticket sales.",
        "Combine population and destination counts, travel surveys and comparable routes. Pilot ridership can calibrate uncertain estimates by direction and time of day.",
    ),
    (
        "Why can a digital photograph look sharp on a phone and blurry in a poster?",
        "The same pixels cover a larger print area. Enlargement exposes limited sampling, compression or focus errors. Viewing distance changes how much detail an observer can resolve.",
    ),
    (
        "Propose a way to compare the maintainability of two software libraries doing similar work.",
        "Give engineers comparable changes, record time, defects and review effort, and compare documentation and tests. Account for familiarity and repeat across several tasks.",
    ),
    (
        "How could a city measure whether a new public square actually brings neighbors together?",
        "A before-and-after survey and matched streets provide a baseline. Count interactions, duration of visits and participation across age groups at comparable hours and seasons.",
    ),
    (
        "海边的沙滩为什么会在不同季节改变宽度？请解释过程并设计一个观察方法。",
        "波浪能量随季节变化，泥沙可能被搬到近岸水下又重新堆积。沿固定断面在类似潮位测量岸线，能区分短时潮汐与长期变化。",
    ),
    (
        "同一段故事改用第一人称和第三人称讲述，读者会有什么不同体验？",
        "第一人称能传递亲密的主观感受，同时限制信息。第三人称可在不同人物间切换，以视角差异制造悬念。",
    ),
    (
        "为什么同样的图书分类方法在儿童阅览室和研究图书馆里效果不同？",
        "儿童倾向按兴趣或插图找到书，研究者依赖学科、索引和版本。分类粒度与读者的检索目标和先验知识相关。",
    ),
    (
        "如何比较两套城市自行车道方案的实际使用体验？",
        "相似路段对照、分时段骑行记录与问卷可评估连续性、绕行和停等。应控制天气和通勤人群变化。",
    ),
    (
        "请解释为什么一杯热茶放在不同材质的容器里降温速度不同。",
        "热量可通过杯壁传导、空气对流和液面蒸发散失。材质、形状和杯盖都会影响散热，比较时要控制水量和初温。",
    ),
    (
        "怎样用普通纸片给初学者解释二进制表示与进位？",
        "每张卡片的权值是相邻卡片的两倍，翻面对应零或一。两个低位单位可以换成一个高位单位，从而演示进位。",
    ),
    (
        "为何同一件陶器在暖光和自然光下会呈现不同的颜色？",
        "不同光源具有不同光谱，釉面选择性反射入射光。视觉适应和周围颜色共同改变人对陶器色彩的判断。",
    ),
    (
        "怎样在一条老街保留原有商业特色的同时改善行人体验？",
        "保留本地店铺与历史立面，调整装卸时段、遮阴和步行空间。分段试点并观察客流及商户反馈。",
    ),
    (
        "请为虚构的河流设计一段用来教授上下游关系的课堂活动。",
        "让学生分组扮演不同河段，通过水流传递标记，观察上游取水或排放如何影响下游，再讨论协调规则。",
    ),
    (
        "两张平均分相同的成绩单为什么能反映不同的学习情况？",
        "均值相同的分数可能有不同的离散程度、极端值和科目结构。结合分布和历次变化才能判断稳定性。",
    ),
    (
        "在没有网络的山谷里，怎样设计一套徒步路线的纸质导览？",
        "以离线地图、方向标志、比例尺、等高线、路口编号及地标交叉定位，按分段里程和地形安排路线。",
    ),
    (
        "如何评估一项社区旧物交换活动是否真正减少了浪费？",
        "应追踪物品后续利用、替代购买和最终丢弃情况。结合对照期和登记访谈估算净减量，避免只计交换次数。",
    ),
)

TICKETS = (
    (
        "shared bicycle docks",
        "Rebalance bikes and empty docks between stations before the commuting peak, using pickup counts and truck capacity.",
    ),
    (
        "library book returns",
        "Sort returned books by shelf, scan outstanding loans and use a reserve cart when the return chute fills.",
    ),
    (
        "bakery preorders",
        "Reserve flour and baking slots for prepaid orders. Stagger oven batches before pickup to limit stale bread.",
    ),
    (
        "outdoor stage equipment",
        "Check microphones and cables, label stage boxes and schedule sound checks before the live event.",
    ),
    (
        "seed exchange",
        "Label seed varieties and germination dates, rotate packets and share planting notes between gardeners.",
    ),
    (
        "campus parcel pickup",
        "Scan package labels at handoff, assign locker spaces and notify recipients of pickup deadlines.",
    ),
    (
        "community pottery workshop",
        "Allocate clay and wheel time and sequence kiln firings to allow drying between stages.",
    ),
    (
        "volunteer translation desk",
        "Assign language pairs, maintain a shared glossary and schedule independent reviews before delivery.",
    ),
    (
        "railway lost property",
        "Catalogue found items by train and time, check ownership details and record each return.",
    ),
    (
        "local film festival",
        "Allocate cinema seats, test subtitles and projection formats and leave time between screenings.",
    ),
    (
        "repair shop spare parts",
        "Organize replacement components by compatible model, track defects and reorder fast-moving parts.",
    ),
    (
        "mobile coffee cart",
        "Prepare beans, milk and cups ahead of the rush and pace espresso orders against grinder capacity.",
    ),
    ("古籍修复室", "按纸张损伤程度排序，为古籍准备适配的修补材料，记录修复过程并安排恒温保存。"),
    ("小学合唱团", "划分声部，按曲目安排排练和伴奏，检查音准并预留演出前的合练时间。"),
    ("社区雨伞借还点", "在雨天高峰前补充可借的伞，登记归还、检查伞骨并晾干后再次上架。"),
    ("山地自行车租赁站", "按车架尺寸安排租车，归还时检查刹车和轮胎，预留维修和清洁时间。"),
    ("城市花卉展", "按花期和颜色安排展台，分批更换花盆并为展期制定浇水计划。"),
    ("博物馆语音导览", "核对展品编号和讲解音轨，检查耳机与播放器电量，归还后统一清洁充电。"),
    ("社区羽毛球馆", "按预约时段分配场地、球拍和球，安排换场间隔并检查球网。"),
    ("剧团服装间", "按演员角色和尺码整理戏服，排练前试穿，演出结束后清洗、修补与归档。"),
    ("大学天文社", "为望远镜分配观测时段，结合云量和星体位置安排活动，记录观测结果。"),
    ("志愿者旧书义卖", "按书籍品相和类别定价，整理摊位，记录售出数量并汇总捐款。"),
    ("地方戏曲录音棚", "按唱段安排演员与乐器录制，调整麦克风和监听音量并备份分轨文件。"),
    ("河畔皮划艇俱乐部", "按预约检查船只、划桨与浮力装备，分配下水批次并记录归还情况。"),
)
