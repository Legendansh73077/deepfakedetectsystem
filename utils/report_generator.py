import os
import json
import csv
import tempfile
from io import BytesIO, StringIO
import pandas as pd
from PIL import Image

# Try to import ReportLab safely
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

# -----------------
# 1. PDF Report Builder
# -----------------
def generate_pdf_report(analysis_type, result, trust_score_res):
    """
    Builds a professional, print-ready PDF forensic report.
    Returns: Bytes of the PDF file.
    """
    if not HAS_REPORTLAB:
        return b""
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer, 
        pagesize=letter,
        rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles (using standard Helvetica font)
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=colors.HexColor('#0f172a'), # Slate 900
        spaceAfter=15
    )
    
    section_title_style = ParagraphStyle(
        'SectionTitle',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=18,
        textColor=colors.HexColor('#1e3a8a'), # Navy Blue
        spaceBefore=15,
        spaceAfter=8,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155') # Slate 700
    )
    
    bullet_style = ParagraphStyle(
        'DocBullet',
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=5
    )
    
    verdict_style = ParagraphStyle(
        'VerdictText',
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor(trust_score_res["color"])
    )
    
    story = []
    
    # Header Banner
    story.append(Paragraph("FORENSIC VERIFICATION REPORT", title_style))
    story.append(Paragraph(f"<b>System</b>: AI Fake News & Deepfake Verification Platform", body_style))
    story.append(Paragraph(f"<b>Timestamp</b>: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S UTC')}", body_style))
    story.append(Paragraph(f"<b>Analysis Scope</b>: {analysis_type} Content Inspection", body_style))
    story.append(Spacer(1, 15))
    
    # Trust Score Section (Styled Table Container)
    score_table_data = [
        [
            Paragraph("<b>VERDICT</b>", body_style), 
            Paragraph("<b>OVERALL TRUST SCORE</b>", body_style)
        ],
        [
            Paragraph(f"{trust_score_res['level'].upper()}<br/><font size=10 color='#64748b'>Prediction: {result.get('prediction', 'Unknown')}</font>", verdict_style),
            Paragraph(f"<font size=28 color='{trust_score_res['color']}'><b>{trust_score_res['score']}/100</b></font>", body_style)
        ]
    ]
    
    score_table = Table(score_table_data, colWidths=[280, 240])
    score_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f8fafc')),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#cbd5e1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#e2e8f0')),
        ('PADDING', (0,0), (-1,-1), 12),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(score_table)
    story.append(Spacer(1, 15))
    
    # Target File Summary
    story.append(Paragraph("Target Summary", section_title_style))
    if analysis_type == "News":
        headline = result.get("headline") or "[No Headline Pasted]"
        story.append(Paragraph(f"<b>Headline Checked</b>: {headline}", body_style))
        story.append(Paragraph(f"<b>Domain Checked</b>: {result.get('source_url') or 'None'}", body_style))
        story.append(Paragraph(f"<b>Author</b>: {result.get('author') or 'None'}", body_style))
        
        # Word counts
        txt = result.get("text", "")
        story.append(Paragraph(f"<b>Content Length</b>: {len(txt.split())} words ({len(txt)} characters)", body_style))
    else:
        story.append(Paragraph(f"<b>Uploaded File</b>: {result.get('filename', 'Unknown_Content')}", body_style))
        if analysis_type == "Image":
            stats = result.get("ela_stats", {})
            story.append(Paragraph(f"<b>Image Dimensions</b>: {result['original_image'].size[0]} x {result['original_image'].size[1]} px", body_style))
            story.append(Paragraph(f"<b>EXIF Camera Model</b>: {result.get('metadata', {}).get('camera_model', 'Unknown')}", body_style))
        elif analysis_type == "Video":
            metrics = result.get("metrics", {})
            story.append(Paragraph(f"<b>Temporal Frames Analyzed</b>: {metrics.get('total_frames_checked', 0)} frames", body_style))
            story.append(Paragraph(f"<b>Face Detection Tracked</b>: {'Yes' if metrics.get('faces_detected_in_sequence', False) else 'No'}", body_style))
            
    story.append(Spacer(1, 15))
    
    # Forensic Explanations / Reasons
    story.append(Paragraph("Forensic Reasoning & Findings", section_title_style))
    story.append(Paragraph("Below is the explainable audit path highlighting verified features, anomalies, or consistency discrepancies:", body_style))
    story.append(Spacer(1, 5))
    
    reasons = result.get("reasons", [])
    if reasons:
        for r in reasons:
            story.append(Paragraph(f"• {r}", bullet_style))
    else:
        story.append(Paragraph("• No outstanding anomalies detected. Content matches authentic distribution benchmarks.", bullet_style))
        
    story.append(Spacer(1, 15))
    
    # Score Breakdown Table
    story.append(Paragraph("Detailed Component Breakdown", section_title_style))
    breakdown_data = [["Security Vector", "Vector Score"]]
    for k, v in trust_score_res.get("breakdown", {}).items():
        breakdown_data.append([k, f"{int(v)}/100"])
        
    breakdown_table = Table(breakdown_data, colWidths=[280, 240])
    breakdown_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1e3a8a')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,0), 6),
        ('PADDING', (0,0), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f8fafc')]),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
    ]))
    story.append(breakdown_table)
    story.append(Spacer(1, 15))
    
    # Embed Image Heatmap if Image is verified (highly professional!)
    if analysis_type == "Image" and "original_image" in result and "ela_image" in result:
        story.append(Paragraph("Visual Evidence Heatmap (ELA)", section_title_style))
        story.append(Paragraph("The image below displays the Error Level Analysis (ELA) resave error. High brightness hotspots indicate localized edits or compression differences.", body_style))
        story.append(Spacer(1, 5))
        
        # Save ELA to a temporary PNG file for reportlab flowable embedding
        temp_dir = tempfile.gettempdir()
        temp_img_path = os.path.join(temp_dir, "report_ela_tmp.png")
        
        try:
            # Resize image to fit nicely on page without overflowing (width ~ 250px)
            ela_resized = result["ela_image"].resize((250, int(250 * result["ela_image"].size[1] / result["ela_image"].size[0])))
            ela_resized.save(temp_img_path)
            
            # Embed image in report flowable list
            rl_img = RLImage(temp_img_path, width=250, height=ela_resized.size[1])
            story.append(rl_img)
        except Exception as e:
            story.append(Paragraph(f"<i>Could not render evidence thumbnail: {str(e)}</i>", body_style))
            
    # Page Footer Note
    story.append(Spacer(1, 20))
    story.append(Paragraph("<i>Disclaimer: This report is compiled algorithmically using computer vision, NLP, and neural metrics. It is designed to assist fact-checkers and researchers and should be cross-referenced with additional journalistic verification tools.</i>", ParagraphStyle('Footer', parent=body_style, fontSize=8, leading=10, textColor=colors.HexColor('#94a3b8'))))
    
    # Build Document
    try:
        doc.build(story)
    except Exception as e:
        # Retry without image if build fails due to image paths
        story = [p for p in story if not isinstance(p, RLImage)]
        doc.build(story)
        
    pdf_bytes = buffer.getvalue()
    buffer.close()
    
    # Clean up temp file
    if 'temp_img_path' in locals() and os.path.exists(temp_img_path):
        try:
            os.remove(temp_img_path)
        except Exception:
            pass
            
    return pdf_bytes

# -----------------
# 2. CSV Report Builder
# -----------------
def generate_csv_report(analysis_type, result, trust_score_res):
    """
    Builds a CSV summary of verification metrics.
    """
    output = StringIO()
    writer = csv.writer(output)
    
    writer.writerow(["AI Fake News & Deepfake Verification System - Summary Report"])
    writer.writerow(["Generated Timestamp", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S UTC")])
    writer.writerow([])
    writer.writerow(["Analysis Type", analysis_type])
    writer.writerow(["Verdict Classification", result.get("prediction", "Unknown")])
    writer.writerow(["Confidence Probability", f"{result.get('confidence', 0.0) * 100:.2f}%"])
    writer.writerow(["Risk Assessment Level", trust_score_res["level"]])
    writer.writerow(["Overall Trust Score", f"{trust_score_res['score']}/100"])
    writer.writerow([])
    
    writer.writerow(["Detailed Component Breakdown"])
    for k, v in trust_score_res.get("breakdown", {}).items():
        writer.writerow([k, f"{int(v)}/100"])
    writer.writerow([])
    
    writer.writerow(["Forensic Explanations"])
    for r in result.get("reasons", []):
        writer.writerow([r])
        
    csv_str = output.getvalue()
    output.close()
    return csv_str.encode('utf-8')

# -----------------
# 3. JSON Report Builder
# -----------------
def generate_json_report(analysis_type, result, trust_score_res):
    """
    Builds a JSON document containing complete analysis dictionaries.
    """
    report_dict = {
        "report_info": {
            "platform": "AI Fake News & Deepfake Verification System",
            "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "type": analysis_type
        },
        "overall_assessment": {
            "trust_score": trust_score_res["score"],
            "risk_level": trust_score_res["level"],
            "verdict": result.get("prediction"),
            "confidence": float(result.get("confidence", 0.0))
        },
        "breakdown": trust_score_res.get("breakdown", {}),
        "explanations": result.get("reasons", [])
    }
    
    # Strip non-serializable objects (like PIL Images or frames) from the results
    cleaned_result = {}
    for k, v in result.items():
        if isinstance(v, (str, int, float, bool, list, dict)) or v is None:
            cleaned_result[k] = v
            
    report_dict["raw_analysis_payload"] = cleaned_result
    
    return json.dumps(report_dict, indent=4).encode('utf-8')
