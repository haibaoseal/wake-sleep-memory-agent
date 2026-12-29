"""Held outside the worker. Descriptor, designated claim and contradictory foil."""

REFERENCES = (
    (
        "Library return counts can include duplicate scans when a kiosk retries the same transaction.",
        "A repeated transaction can count a book twice.",
        "Every recorded return necessarily represents a different book.",
    ),
    (
        "The shuttle map displays the last position available until the next batch of location updates.",
        "The displayed location can be outdated.",
        "The icon always shows the vehicle's current location instantly.",
    ),
    (
        "Expired ticket reservations release seats held in a shopping cart back into the concert inventory.",
        "Seats held for an unfinished order can become available again.",
        "A seat in an abandoned cart can never be offered again.",
    ),
    (
        "A blocked oven entrance delays trays despite the bakery having unused cooking capacity.",
        "A rack blocked access to the oven.",
        "All trays could freely enter the oven throughout the inspection.",
    ),
    (
        "A reduced photograph used for a print lacks the fine lines and resolution of the full size image.",
        "The printer received a less detailed image.",
        "The printer received the full original image with all details intact.",
    ),
    (
        "A brief drum sound between observations escapes a periodic recording of sound levels.",
        "The drum hit occurred between measurements.",
        "The instrument measured the entire hit continuously.",
    ),
    (
        "Shipping an order requires the last outstanding piece to arrive before the warehouse can dispatch.",
        "The parcel had to wait for a missing part.",
        "The parcel was dispatched before the late part arrived.",
    ),
    (
        "A shared nickname is not a unique identifier and two roster records were merged.",
        "Two different people had the same nickname.",
        "Each volunteer had a unique nickname.",
    ),
    (
        "The mural scale error comes from treating centimetres as metres without converting the input number.",
        "The units were not converted correctly.",
        "The units were converted correctly before the number was entered.",
    ),
    (
        "The mean reading room visit is sensitive to one individual staying unusually long.",
        "One long stay can raise the average duration.",
        "A long visit has no effect on the mean duration.",
    ),
    (
        "Missing garden moisture samples were replaced with zeros when the sensor lost power.",
        "The chart used zero for missing readings.",
        "The sensor actually measured zero moisture throughout the failure.",
    ),
    (
        "The gift shop survey excludes nonbuyers and overlooks festival visitors who did not purchase souvenirs.",
        "The survey excluded visitors who made no purchase.",
        "Every visitor was surveyed regardless of purchase.",
    ),
    (
        "一人可能对应多张票联，按票联数统计会把同一个人重复计数。",
        "同一名访客可能被重复统计。",
        "每张票联一定对应一名不同的访客。",
    ),
    (
        "离线展馆导览资料印刷较早，地址变化没有同步到纸面。",
        "纸质导览册上的地址已经过时。",
        "导览册已经印上了最新地址。",
    ),
    (
        "窗口按目的地分流且不允许更换，忙闲不均会拉长部分旅客的排队时间。",
        "旅客不能自由换到空闲窗口。",
        "所有旅客都可以随时换到空闲窗口。",
    ),
    (
        "调查只计算已熟果实，成熟较慢的北坡有一部分果实没被计入。",
        "北坡还有没被统计的未成熟果子。",
        "北坡的所有果子在调查时都已经成熟。",
    ),
    (
        "收音位置改变人声和环境声的比例，远处录音中的掌声会遮住台词。",
        "远处的录音设备收到了更多掌声。",
        "远处的录音完全没有掌声。",
    ),
    (
        "把商品编码当作数字储存会丢掉前导零，使条码字符串不再相同。",
        "电子表格去掉了条码开头的零。",
        "电子表格保留了条码的全部前导零。",
    ),
    (
        "教室时钟走快导致门禁系统记录的标准时间比学生看到的时间早。",
        "教室的钟比标准时间快。",
        "教室的钟比标准时间慢。",
    ),
    (
        "雨后褪色的指路箭头与海报底色对比不足，难以辨别方向。",
        "箭头和背景的颜色变得相近。",
        "雨后箭头和背景之间的颜色差异变大了。",
    ),
    (
        "等量进水与出水互相抵消，水箱液位保持稳定仍然存在水流。",
        "进水量和出水量相等。",
        "进水量一直大于出水量。",
    ),
    (
        "两个门店销量不同，整体退货率取决于销量权重，直接平均不一定正确。",
        "两家店的销量不同。",
        "两家店的销量完全相同。",
    ),
    (
        "相机重置后日期信息有误，依赖日期的照片排序不再反映拍摄先后。",
        "相机记录了错误的日期。",
        "相机为所有照片记录了正确日期。",
    ),
    (
        "裁切有损耗，只考虑成品长度会漏算切口消耗的材料。",
        "每次裁切都会损耗一些纸。",
        "裁切过程中没有任何纸张损耗。",
    ),
)
