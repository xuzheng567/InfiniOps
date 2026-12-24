from pathlib import Path
import hashlib, json, argparse
from xml.sax.saxutils import escape
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader
import pypdfium2 as pdfium

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--font',required=True)
parser.add_argument('--bold-font',required=True)
fonts=parser.parse_args()
pdfmetrics.registerFont(TTFont('CJK',fonts.font,subfontIndex=0))
pdfmetrics.registerFont(TTFont('CJK-Bold',fonts.bold_font,subfontIndex=0))
pdfmetrics.registerFontFamily('CJK',normal='CJK',bold='CJK-Bold',italic='CJK',boldItalic='CJK-Bold')
INK=HexColor('#173943');TEAL=HexColor('#147D84');GRAY=HexColor('#52616B');LIGHT=HexColor('#EEF5F6');AMBER=HexColor('#925415')
styles={
 'body':ParagraphStyle('body',fontName='CJK',fontSize=10,leading=15.5,textColor=INK,spaceAfter=7,wordWrap='CJK'),
 'small':ParagraphStyle('small',fontName='CJK',fontSize=8.3,leading=12.5,textColor=GRAY,spaceAfter=5,wordWrap='CJK'),
 'version':ParagraphStyle('version',fontName='CJK',fontSize=7.9,leading=12,textColor=INK,spaceAfter=5,wordWrap='CJK'),
 'heading':ParagraphStyle('heading',fontName='CJK-Bold',fontSize=12,leading=18,textColor=TEAL,spaceBefore=10,spaceAfter=7),
 'title':ParagraphStyle('title',fontName='CJK-Bold',fontSize=23,leading=31,textColor=INK,spaceAfter=8),
 'sub':ParagraphStyle('sub',fontName='CJK',fontSize=11,leading=17,textColor=GRAY,spaceAfter=8),
 'cell':ParagraphStyle('cell',fontName='CJK',fontSize=8.7,leading=13,textColor=INK,wordWrap='CJK'),
 'th':ParagraphStyle('th',fontName='CJK-Bold',fontSize=8.4,leading=12,textColor=white,wordWrap='CJK'),
}
story=[]
def p(text,style='body'):
 return Paragraph(text,styles[style])
def add(text,style='body'):story.append(p(text,style))
def heading(text):add(text,'heading')
def table(rows,widths):
 data=[[p(escape(str(v)), 'th' if i==0 else 'cell') for v in row] for i,row in enumerate(rows)]
 t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),TEAL),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT,white]),('LINEBELOW',(0,-1),(-1,-1),.5,HexColor('#CBDADD'))]))
 story.extend([t,Spacer(1,7)])
def callout(text):
 t=Table([[p(text)]],colWidths=[511.28]);t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),HexColor('#FFF4E5')),('BOX',(0,0),(-1,-1),.5,HexColor('#E5C89A')),('LEFTPADDING',(0,0),(-1,-1),10),('RIGHTPADDING',(0,0),(-1,-1),10),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),3)]));story.extend([t,Spacer(1,5)])

add('九齿开发赛道 · 中期报告','title')
add('赛题 1-1｜使用九齿优化 InfiniLM 推理性能','sub')
add('<b>小组：</b>你说的都　　<b>成员：</b>徐峥　　<b>GitHub：</b>xuzheng567')
add('整理日期：2026-12-21　｜　性能数据测量日期：2026-12-03 至 12-04','small')
callout('<b>阶段结论：</b>已在 MetaX C550 上完成运行验证、27B 模型基线、瓶颈分析及 GDN 优化候选实测。候选尚未通过完整模型正确性验收，保持默认关闭；其他模型仍需补齐验证。')

heading('01　参赛范围与三个模型的进度')
add('本次仅参加赛题 1-1，覆盖其三个模型子题；不参加赛题 1-2（九齿编译器优化）。开发优先级目前为 Qwen3.8-27B，三个模型共享优化代码，分别记录验证结果。')
table([
 ['模型子题','已完成','未完成 / 当前状态'],
 ['1 · Qwen3-Next-80B-A3B','初期初始化及 skip-load 首次 forward 排查。','首次 forward 失败；补齐状态索引后仍发生原生崩溃。未形成端到端基线，暂缓优化。'],
 ['2 · MiniCPM-V-2_6','初期真实权重文本生成、合成图形图像问答冒烟测试通过。','当前候选尚未重新验证；多模态正确性评估、性能基线与九齿优化对比未完成。'],
 ['3 · Qwen3.8-27B','真实权重 TP2 推理、原生基线、vLLM 对照与 GDN 候选模型测试。','128 输入固定提示 token 对照通过；512 输入候选仍有 token 分歧，未完成完整精度验收。'],
],[125,185,201.28])
add('skip-load 仅跳过参数加载以检查计算路径，不产生有效模型语义结果；本报告不将其列为模型正确性通过。','small')

heading('02　已完成的技术工作')
add('<b>兼容修复：</b>完成九齿、InfiniLM 与配套运行库联调；修复 MetaX FlashAttention 接口输出适配及退出初始化顺序问题。测试卡型为 MetaX C550。')
add('<b>瓶颈定位：</b>参考安装的 vLLM / FLA kernel 实现，定位 GDN prefill 中逐 token 递归、全局 state 反复读写及 key 维串行投影开销。独立 RMSNorm 优化虽有算子收益，模型端到端未建立净收益。')
add('<b>GDN 候选：</b>完成寄存器 state 递归版与 chunk 矩阵版原生 AOT 接入，支持生产 token stride、I32/I64 索引及状态池回写。九齿生成 q/k 预处理和 W/U 矩阵乘；gate、三角逆及 state/output 仍为手写 Triton，不将混合实现描述为全部由九齿生成。')
add('<b>数值修复：</b>针对真实高相关 key 引发的求逆 NaN，改用分块递归三角逆；对跨 chunk state 更新保留高低位乘积，修复新增回归测试中的累计误差。未通过放宽容差处理失败。')

story.append(PageBreak())
add('27B 实测结果与后续计划','title')
add('阶段性结果 · 正确性限制 · 可复核记录','sub')
heading('03　相同条件下的真实模型对比')
add('全部真实权重，BF16、TP2、batch=1、eager，关闭 prefix cache；输入 128/512 token，强制输出 1/32 token，greedy。三个模式在同一驻留模型中同步切换。每场景各模式预热 2 次，以对称顺序交替测试，各取 8 个计时样本中位数；共 24 次预热、96 次计时请求。下表为整请求耗时，不含权重加载。','small')
results_path=OUT/'results.json'
if not results_path.exists():results_path=ROOT/'artifacts/nt-infinilm-perf/qwen3-8-27b/20261204-chunk-model/results.json'
summary=json.loads(results_path.read_text(encoding='utf-8'))['summary']
rows=[['输入/输出\n(token)','原生\n(ms)','寄存器版\n(ms)','chunk 版\n(ms)','chunk 较寄存器版耗时下降','chunk token 与原生对照']]
for s in summary:
 m=s['median_seconds']
 rows.append([f"{s['input_tokens']} / {s['output_tokens']}",f"{m['native']*1000:.2f}",f"{m['register']*1000:.2f}",f"{m['chunk']*1000:.2f}",f"{s['latency_reduction_from_register_pct']:.2f}%",'一致（固定提示）' if s['chunk_matches_native'] else '首个输出 token 即不同'])
table(rows,[59,68,74,74,101,135.28])
callout('<b>结果边界：</b>512 输入两行仅为未通过精度验收候选的运行时间，不能作为已合格的模型加速结果。128 输入仅覆盖固定提示；约 0.5%-1% 的长输出耗时变化尚未建立稳定统计意义。')
add('寄存器版在 128→1、128→32、512→1 的固定提示上与原生 token 一致；512→32 从第 4 个输出 token 起偏离。chunk 版在 128 输入两场景一致，但 512 输入从第 1 个输出 token 起偏离。未将任何分歧直接认定为无害舍入。','small')

heading('04　验证结果及性能分析')
add('<b>算子与接口：</b>最终 132 项 API / FP64 参考 / 回退 / 生成器测试通过；两卡合计 96 组真实 T128 层输入的输出及最终 state 对原生满足既定容差（rtol=0.02，atol=0.005）。这些检查不覆盖完整模型精度，也不覆盖 T512 的全部真实层输入分布。')
add('<b>算子计时：</b>T512、token stride=5120、索引状态池场景，chunk 约 378-430µs，寄存器版约 717-840µs，原生约 23.54-23.56ms。I32/I64 分别测量，预热后采用 CUDA graph / event 计时，保留全部阶段开销。')
add('<b>模型 profile：</b>确认调用了九齿 q/k 及完整 chunk 管线，无寄存器递归回退；state/output 约占 GDN 累计 GPU 时间的 79%，九齿 W/U 约占 5%。后续应优先兼顾 state/output 实现效率与数值精度。')

heading('05　未完成问题与下一阶段计划')
add('① 优先抓取 512 输入的逐层输出、state 与末层 logits，定位 token 分歧；正确性通过后再评价净收益。② 在固定数据集、更长序列与更多输入上补齐模型验证和稳定性测试。③ 完成 80B 功能验证及 MiniCPM-V 当前候选复验，再分别建立基线与优化对比。④ 按赛题要求补充目标平台验证；当前 C550 测试结果不代表六平台适配完成。')

heading('06　代码版本')
branch='2026-autumn-xuzheng567-1-1-models-1-2-3'
add(f'分支（四个仓库）：{branch}','version')
for repo,sha in [('InfiniOps','362777548d8acb108c1e022ab111c988e50718a0'),('InfiniLM','054f8c51a15288bb6cdb1dadc6cdf01ee8bcbf75'),('ninetoothed','07f85d99d75ab503127b652136c1d58c996259a6'),('InfiniCore','b350edf6d06f6c312ac7eb2c115008799e05e5e6')]:
 url=f'https://github.com/xuzheng567/{repo}'
 add(f'<link href="{url}" color="#147D84">{url}</link>　commit：<link href="{url}/commit/{sha}" color="#147D84">{sha}</link>','version')

def page(canvas,doc):
 canvas.saveState()
 w,h=doc.pagesize
 canvas.setStrokeColor(TEAL);canvas.setLineWidth(2);canvas.line(42,h-29,w-42,h-29)
 canvas.setFont('CJK',8);canvas.setFillColor(GRAY)
 canvas.drawString(42,23,'2026 秋季启元人工智能大赛  |  你说的都 · 徐峥  |  赛题 1-1')
 canvas.drawRightString(w-42,23,f'{doc.page} / 2')
 canvas.restoreState()

target=OUT/'你说的都_九齿开发赛道_中期报告.pdf'
doc=SimpleDocTemplate(str(target),pagesize=(595.28,841.89),leftMargin=42,rightMargin=42,topMargin=43,bottomMargin=40,title='你说的都 - 九齿开发赛道中期报告',author='徐峥',subject='赛题1-1：使用九齿优化InfiniLM推理性能')
doc.build(story,onFirstPage=page,onLaterPages=page)
reader=PdfReader(target)
assert len(reader.pages)==2,f'Unexpected page count: {len(reader.pages)}'
text='\n'.join(p.extract_text() or '' for p in reader.pages)
for required in ('你说的都','徐峥','132','9.55%','不参加赛题 1-2','未完成','80B'):
 assert required in text,required
(OUT/'extracted.txt').write_text(text,encoding='utf-8')
render=OUT/'preview';render.mkdir(exist_ok=True)
pdf=pdfium.PdfDocument(str(target))
for i in range(len(pdf)):
 pdf[i].render(scale=1.6).to_pil().save(render/f'page-{i+1}.png')
print(json.dumps({'path':str(target),'pages':len(reader.pages),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()},ensure_ascii=False))
