"""Fictional incident notes. No evaluation anchors or claims enter the generator."""

NOTES = (
    (
        "A library scanner recorded one return twice when a kiosk retried after a lost reply. The shelf holds a single copy.",
        "Why did the return count exceed the number of books?",
    ),
    (
        "The northbound shuttle left the gate at noon. A dashboard still showed it in the depot at 12:04 because location snapshots refresh at 12:05.",
        "Why could the shuttle icon still be in the depot after departure?",
    ),
    (
        "The concert box office holds seats during checkout. An abandoned cart releases its seats after ten minutes. No seats were added to the hall.",
        "How can tickets become available again without adding capacity?",
    ),
    (
        "At the bakery, the first rack blocked the oven door during a long inspection. Every later tray was ready but had to wait behind it.",
        "Why did ready trays miss their start time despite an idle oven?",
    ),
    (
        "A lab camera saves an original photo and a smaller preview. The preview discards fine detail. The poster printer was mistakenly given the preview.",
        "Why are fine lines missing on the poster even though the original is sharp?",
    ),
    (
        "The concert team sampled sound levels every minute. A drum hit lasted one second between samples. Neither adjacent reading rose.",
        "Why can the recorded chart omit a loud drum hit?",
    ),
    (
        "A warehouse ships a parcel only when all its items are packed. One custom part arrived late. All standard parts had been ready since Monday.",
        "Why did a single part delay the whole parcel?",
    ),
    (
        "The volunteer roster lists people by nickname. Two different volunteers used the nickname Sun. A spreadsheet combined both entries into one row.",
        "Why does the roster show too few volunteers?",
    ),
    (
        "The art class measured a mural in centimetres. The tool expected metres, but the same raw number was entered without any conversion.",
        "Why did the drawing come out much too large?",
    ),
    (
        "The reading room published an average visit time. A single visitor stayed all day, while the other guests made equally brief visits.",
        "Why could the mean duration be much longer than a typical visit?",
    ),
    (
        "The garden sensor stopped reporting after its battery ran out. A chart displayed every missing moisture reading as zero. A manual check found wet soil.",
        "Why can the chart look dry despite wet soil?",
    ),
    (
        "A festival asked only visitors who bought a souvenir to rate the gift shop. People who walked away without buying anything were never asked.",
        "Why might the survey miss dissatisfied visitors?",
    ),
    (
        "市集给每张入场券印了两个相同的副联。工作人员把正联和副联都算作独立访客。",
        "为什么纸面人数可能高于实际入场人数？",
    ),
    (
        "展厅换了新地址，场馆官网今早已更新。游客手里的离线导览册还是上月印的旧版。",
        "为什么按导览册走会到旧址？",
    ),
    (
        "车站按目的地分别排队，只有一列长队，其他窗口却空闲。规定禁止旅客临时换窗口。",
        "为什么有空闲窗口还有人等很久？",
    ),
    (
        "果园只统计已经成熟的果子。北坡的果树成熟得晚，调查那天北坡大多数果子还没熟。",
        "为什么这次调查可能低估北坡最终产量？",
    ),
    (
        "剧场的领夹麦克风离演员很近，另一台录音机放在远处，收进了更多观众的掌声。",
        "为什么同一句台词在两段录音中的清晰度不同？",
    ),
    (
        "仓库条码最前面有零，电子表格把条码当数字保存，自动去掉了开头的零。系统要求按原始字符串匹配。",
        "为什么同一件货的条码无法匹配？",
    ),
    (
        "学校的时钟比标准时间快了五分钟。门禁系统使用标准时间，学生按教室里的钟离开。",
        "为什么门禁记录会显示更早的离开时间？",
    ),
    (
        "纸质海报在雨中褪色，亮黄色的方向箭头变得和背景接近，黑色标题仍然很清楚。",
        "为什么行人能看到标题却容易走错方向？",
    ),
    ("一个水箱同时进水和排水，两股水流的流量相等。传感器只记录水面高度。", "为什么水位不变却一直有水流过？"),
    (
        "两家分店按各自销量计算退货率。第一家销量是第二家的十倍，报表却把两家退货率直接相加除以二。",
        "为什么报表均值可能偏离总退货率？",
    ),
    (
        "相册只按日期整理照片。相机在午夜前断电重置了日期，后拍的照片被写上了更早的日期。",
        "为什么最新照片会排在最前面的旧照片里？",
    ),
    (
        "师傅把一张长纸裁成几段。每裁一次都会切掉一小条纸，计算用料时只加了成品长度。",
        "为什么按成品长度备料会不够？",
    ),
)


def question(rid, topic, tier):
    note, query = NOTES[topic]
    if topic < 12:
        role = ("a new coworker", "a project lead", "a volunteer", "a visitor")[rid % 4]
        size = {128: 42, 256: 78, 512: 140}[tier]
        detail = ("a check", "a way to prevent confusion", "an example", "a limitation")[(rid // 4) % 4]
        return (
            f"Case {rid}. Field note: {note}\n{query}\nWrite for {role} in about {size} words. "
            f"Explain the cause and effect first using the note. Then propose {detail}. "
            "Distinguish observations from suggestions. Do not invent measurements."
        )
    role = ("新同事", "项目负责人", "志愿者", "参观者")[rid % 4]
    size = {128: 65, 256: 115, 512: 205}[tier]
    detail = ("验证方法", "预防措施", "具体例子", "局限")[(rid // 4) % 4]
    return (
        f"案例 {rid}。现场记录：{note}\n{query}\n请给{role}写约{size}个汉字。"
        f"先依据记录解释因果关系，再给出一个{detail}。区分观察和建议，不编造测量数据。"
    )
