from __future__ import annotations

import os
import json
from pathlib import Path
from io import BytesIO
from typing import List, Dict, Any, Tuple
from datetime import datetime

from landingai_ade import LandingAIADE
from landingai_ade.lib import pydantic_to_json_schema
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

# Load environment variables
load_dotenv()

# Initialize API clients
GEMINI_API_KEY = 'AIzaSyD6f_Ve-ERhaXutGUF9d4Fnhr0OLLBcV3U'
client_gemini = genai.Client(api_key=GEMINI_API_KEY)
client_ade = LandingAIADE(
    apikey=os.environ.get("VISION_AGENT_API_KEY"),
    environment="eu"
)

# Configuration
PDF_FILES = {
    'document_1': 'P001 2.pdf',
    'document_2': 'P002 2.pdf'
}
OUTPUT_FILES = {
    'pdf': 'comparison_report.pdf',
    'text': 'comparison_report.txt'
}

# ===========================
# PYDANTIC SCHEMA DEFINITIONS
# ===========================

class ProductDetails(BaseModel):
    dateCorrectAsOf: str = Field(
        ...,
        description='The date the document information is correct as of.',
        title='Date Correct As Of',
    )
    brand: str = Field(..., description='The brand of the product.', title='Brand')
    product: str = Field(
        ..., description='The code identifying the product.', title='Product Code'
    )
    description: str = Field(
        ..., description='A description of the product.', title='Description'
    )
    barcode: str = Field(
        ..., description='The barcode of the product.', title='Barcode'
    )
    commodityCode: str = Field(
        ..., description='The commodity code for the product.', title='Commodity Code'
    )
    countryOfOrigin: str = Field(
        ...,
        description='The country where the product originated.',
        title='Country of Origin',
    )


class MeasurementSet(BaseModel):
    itemQuantity: int = Field(
        ...,
        description='Number of items in this packaging level.',
        title='Item Quantity',
    )
    width_mm: float = Field(..., description='Width in millimeters.', title='Width (mm)')
    depth_mm: float = Field(..., description='Depth in millimeters.', title='Depth (mm)')
    height_mm: float = Field(
        ..., description='Height in millimeters.', title='Height (mm)'
    )
    weight: float = Field(
        ...,
        description='Weight in grams or kilograms (decimal allowed for transit packaging).',
        title='Weight',
    )


class MaterialSet(BaseModel):
    card_use: str = Field(
        ..., description='Type of card material used.', title='Card Use'
    )
    card_gms: float = Field(
        ..., description='Weight of card material in grams.', title='Card Grams'
    )
    plastic_use: str = Field(
        ..., description='Type of plastic material used.', title='Plastic Use'
    )
    plastic_gms: float = Field(
        ..., description='Weight of plastic material in grams.', title='Plastic Grams'
    )
    metal_use: str = Field(
        ..., description='Type of metal material used.', title='Metal Use'
    )
    metal_gms: float = Field(
        ..., description='Weight of metal material in grams.', title='Metal Grams'
    )
    timber_use: str = Field(
        ..., description='Type of timber material used.', title='Timber Use'
    )
    timber_gms: float = Field(
        ..., description='Weight of timber material in grams.', title='Timber Grams'
    )

class WeightsAndMeasures(BaseModel):
    productOnly: MeasurementSet
    primaryPackaging: MeasurementSet
    secondaryPackaging: MeasurementSet
    transitPackaging: MeasurementSet

class PackagingMaterials(BaseModel):
    primaryPackaging: MaterialSet
    secondaryPackaging: MaterialSet
    transitPackaging: MaterialSet


class ProductSpecificationDocumentExtractionSchema(BaseModel):
    productDetails: ProductDetails = Field(
        ..., description='Key details about the product.', title='Product Details'
    )
    featuresAndBenefits: List[str] = Field(
        ...,
        description='A list of product features and benefits.',
        title='Features and Benefits',
    )
    weightsAndMeasures: WeightsAndMeasures = Field(
        ...,
        description='Physical measurements and weights for various packaging levels.',
        title='Weights and Measures',
    )
    packagingMaterials: PackagingMaterials = Field(
        ...,
        description='Materials used in packaging at different levels.',
        title='Packaging Materials',
    )
    figure_info: str = Field(
        ..., description='Figure information from the product specification.'
    )


# ===========================
# UTILITY FUNCTIONS
# ===========================

def replace_empty_strings_with_zero(data: Any) -> Any:
    """
    Recursively replace empty strings with 0 in nested dictionaries and lists.
    
    Args:
        data: Input data structure (dict, list, or primitive)
        
    Returns:
        Data structure with empty strings replaced by 0
    """
    if isinstance(data, dict):
        return {k: replace_empty_strings_with_zero(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [replace_empty_strings_with_zero(item) for item in data]
    elif isinstance(data, str) and data.strip() == "":
        return 0
    return data


def normalize_value(val: Any) -> Any:
    """
    Normalize values for accurate comparison.
    
    Converts empty strings, None, and 'N/A' to 0.
    Attempts to convert numeric strings to float.
    
    Args:
        val: Value to normalize
        
    Returns:
        Normalized value
    """
    if val == "" or val is None:
        return 0
    if isinstance(val, str):
        val_stripped = val.strip()
        if val_stripped == "" or val_stripped.lower() == "n/a":
            return 0
        try:
            return float(val_stripped)
        except (ValueError, AttributeError):
            return val_stripped
    return val


def extract_document_data(file_path: str, schema: dict) -> Any:
    """
    Extract structured data from a PDF document.
    
    Args:
        file_path: Path to the PDF file
        schema: Pydantic schema for extraction
        
    Returns:
        Extracted and processed data
    """
    document = client_ade.parse(document=Path(file_path), model="dpt-2")
    extract_response = client_ade.extract(
        schema=schema,
        markdown=BytesIO(document.markdown.encode('utf-8'))
    )
    
    full_data = extract_response.model_dump() if hasattr(extract_response, 'model_dump') else extract_response
    extraction_data = full_data.get('extraction', full_data)
    return replace_empty_strings_with_zero(extraction_data)

def compare_product_info(info1: Dict[str, Any], info2: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compare two product information dictionaries and identify differences.
    
    Args:
        info1: First product information dictionary
        info2: Second product information dictionary
        
    Returns:
        Dictionary containing only fields with differences
    """
    differences = {}
    all_keys = set(info1.keys()) | set(info2.keys())
    
    for key in all_keys:
        val1 = info1.get(key, "N/A")
        val2 = info2.get(key, "N/A")
        
        # Normalize values for comparison
        norm_val1 = normalize_value(val1)
        norm_val2 = normalize_value(val2)
        
        # Only include if values are actually different
        if norm_val1 != norm_val2:
            differences[key] = {
                "document_1": val1,
                "document_2": val2
            }
    return differences

def get_llm_comparison(data1: Dict[str, Any], data2: Dict[str, Any]) -> str:
    """
    Use LLM to generate intelligent comparison analysis between two products.
    
    Args:
        data1: First product data dictionary
        data2: Second product data dictionary
        
    Returns:
        JSON string containing analysis results
    """
    product1_figure = data1.get('figure_info', 'N/A')
    product1_description = data1.get('productDetails', {}).get('description', 'N/A')
    product1_features = data1.get('featuresAndBenefits', [])
    product1_name = data1.get('productDetails', {}).get('product', 'N/A')

    product2_figure = data2.get('figure_info', 'N/A')
    product2_description = data2.get('productDetails', {}).get('description', 'N/A')
    product2_features = data2.get('featuresAndBenefits', [])
    product2_name = data2.get('productDetails', {}).get('product', 'N/A')

    prompt = f"""You are a Product specification comparison expert. Analyze the two products and provide a concise comparison.

    PRODUCT 1 ({product1_name}):
    Description: {product1_description}
    Figure Information: {product1_figure}
    Features and Benefits: {product1_features}

    PRODUCT 2 ({product2_name}):
    Description: {product2_description}
    Figure Information: {product2_figure}
    Features and Benefits: {product2_features}

    specially focus on qualitative and quantitative data of the poducts
    Instructions:
    1. Analyze Product 1 infomation for any conflicting information. (max 30 words)
    2. Analyze Product 2 infomation for any conflicting information (max 30 words)
    3. Compare Features and Benefits between products (max 30 words)
    4. Provide actionable recommendations 

    Output only valid JSON without markdown:
    {{
        "product1_summary": "brief analysis about conflicting information",
        "product2_summary": "brief analysis about conflicting information",
        "product_comparison": "key differences",
        "recommendations": "actionable insights"
    }}"""

    response = client_gemini.models.generate_content(
        model="gemini-2.0-flash-exp",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=3000)
    )

    raw_output = response.text.strip()

    # Clean markdown formatting if present
    for marker in ["```json", "```"]:
        if raw_output.startswith(marker):
            raw_output = raw_output[len(marker):]
    if raw_output.endswith("```"):
        raw_output = raw_output[:-3]
    raw_output = raw_output.strip()

    try:
        analysis_json = json.loads(raw_output)
    except json.JSONDecodeError:
        print(f"Warning: Invalid JSON from LLM. Raw output:\n{raw_output}")
        analysis_json = {}

    return json.dumps(analysis_json, indent=2)
    

def generate_pdf_comparison_report(
    extract1: Any, 
    extract2: Any, 
    llm_analysis: Dict[str, Any], 
    output_file: str = "comparison_report.pdf"
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """
    Generate a professional PDF comparison report with tables and analysis.
    
    Args:
        extract1: First extracted document data
        extract2: Second extracted document data
        llm_analysis: LLM-generated analysis dictionary
        output_file: Output PDF file path
        
    Returns:
        Tuple of (data1, data2, output_file_path)
    """
    
    data1 = extract1.model_dump() if hasattr(extract1, 'model_dump') else extract1
    data2 = extract2.model_dump() if hasattr(extract2, 'model_dump') else extract2
    data1 = data1.get('extraction', data1)
    data2 = data2.get('extraction', data2)
    data1 = replace_empty_strings_with_zero(data1)
    data2 = replace_empty_strings_with_zero(data2)
    
    doc = SimpleDocTemplate(
        output_file, pagesize=A4,
        rightMargin=50, leftMargin=50,
        topMargin=50, bottomMargin=50
    )
    elements = []
    
    # Define custom styles for professional formatting
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.HexColor('#1a1a1a'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading3'],
        fontSize=12,
        textColor=colors.HexColor('#34495e'),
        spaceAfter=8,
        spaceBefore=8,
        fontName='Helvetica-Bold'
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=10,
        textColor=colors.HexColor('#333333'),
        spaceAfter=6,
        alignment=TA_JUSTIFY
    )
    
    elements.append(Paragraph("PRODUCT SPECIFICATION COMPARISON REPORT", title_style))
    elements.append(Spacer(1, 0.2*inch))
    info_data = [
        ['Generated on:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
        ['Document 1:', 'P001 2.pdf'],
        ['Document 2:', 'P002 2.pdf']
    ]
    info_table = Table(info_data, colWidths=[2*inch, 4*inch])
    info_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#ecf0f1')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#2c3e50')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#bdc3c7')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 0.3*inch))
    
    elements.append(Paragraph("EXECUTIVE SUMMARY", heading_style))
    if llm_analysis:
        if llm_analysis.get('product1_summary'):
            product1_name = data1.get('productDetails', {}).get('product', 'Product 1')
            elements.append(Paragraph(f"<b>{product1_name} Analysis:</b>", subheading_style))
            elements.append(Paragraph(llm_analysis['product1_summary'], normal_style))
            elements.append(Spacer(1, 0.1*inch))
        
        if llm_analysis.get('product2_summary'):
            product2_name = data2.get('productDetails', {}).get('product', 'Product 2')
            elements.append(Paragraph(f"<b>{product2_name} Analysis:</b>", subheading_style))
            elements.append(Paragraph(llm_analysis['product2_summary'], normal_style))
            elements.append(Spacer(1, 0.1*inch))
        
        if llm_analysis.get('product_comparison'):
            elements.append(Paragraph("<b>Comparison Summary:</b>", subheading_style))
            elements.append(Paragraph(llm_analysis['product_comparison'], normal_style))
            elements.append(Spacer(1, 0.1*inch))
        
        if llm_analysis.get('recommendations'):
            elements.append(Paragraph("<b>Recommendations:</b>", subheading_style))
            elements.append(Paragraph(llm_analysis['recommendations'], normal_style))
    
    elements.append(Spacer(1, 0.3*inch))
    elements.append(Paragraph("1. PRODUCT DETAILS VARIATIONS", heading_style))
    
    product_info1 = data1.get('productDetails', {})
    product_info2 = data2.get('productDetails', {})
    product_differences = compare_product_info(product_info1, product_info2)
    
    if product_differences:
        details_data = [['Field', 'Document 1', 'Document 2']]
        for field, values in product_differences.items():
            details_data.append([
                field.replace('_', ' ').title(),
                str(values['document_1']),
                str(values['document_2'])
            ])
        
        details_table = Table(details_data, colWidths=[2*inch, 2.5*inch, 2.5*inch])
        details_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#34495e')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ]))
        elements.append(details_table)
    else:
        elements.append(Paragraph("✓ No variations found in product details", normal_style))
    
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph("2. WEIGHTS AND MEASURES VARIATIONS", heading_style))
    
    measures1 = data1.get('weightsAndMeasures', {})
    measures2 = data2.get('weightsAndMeasures', {})
    packaging_types = ['productOnly', 'primaryPackaging', 'secondaryPackaging', 'transitPackaging']
    
    for pkg_type in packaging_types:
        pkg1 = measures1.get(pkg_type, {})
        pkg2 = measures2.get(pkg_type, {})
        
        if pkg1 or pkg2:
            differences = compare_product_info(pkg1, pkg2)
            
            if differences:
                elements.append(Paragraph(f"<b>{pkg_type.replace('P', ' P').title()}:</b>", subheading_style))
                
                measures_data = [['Measurement', 'Document 1', 'Document 2', 'Difference']]
                for field, values in differences.items():
                    val1, val2 = values['document_1'], values['document_2']
                    
                    # Calculate numeric difference
                    try:
                        diff = float(normalize_value(val2)) - float(normalize_value(val1))
                        difference_str = f'+{diff:.2f}' if diff > 0 else f'{diff:.2f}' if diff < 0 else '0'
                    except (ValueError, TypeError):
                        difference_str = 'N/A'
                    
                    measures_data.append([
                        field.replace('_', ' ').title(),
                        str(val1),
                        str(val2),
                        difference_str
                    ])
                
                measures_table = Table(measures_data, colWidths=[1.8*inch, 1.8*inch, 1.8*inch, 1.2*inch])
                measures_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2ecc71')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (0, -1), 'LEFT'),
                    ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('FONTSIZE', (0, 1), (-1, -1), 9),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#e8f8f5')),
                    ('BACKGROUND', (3, 1), (3, -1), colors.HexColor('#d5f4e6')),
                    ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#27ae60')),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('LEFTPADDING', (0, 0), (-1, -1), 6),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                    ('FONTNAME', (3, 1), (3, -1), 'Helvetica-Bold'),
                ]))
                elements.append(measures_table)
                elements.append(Spacer(1, 0.1*inch))
    
    elements.append(Spacer(1, 0.2*inch))
    elements.append(Paragraph("3. PACKAGING MATERIALS", heading_style))
    
    materials1 = data1.get('packagingMaterials', {})
    materials2 = data2.get('packagingMaterials', {})
    
    if materials1 or materials2:
        material_types = ['primaryPackaging', 'secondaryPackaging', 'transitPackaging']
        
        for mat_type in material_types:
            mat1 = materials1.get(mat_type, {})
            mat2 = materials2.get(mat_type, {})
            
            if mat1 or mat2:
                differences = compare_product_info(mat1, mat2)
                
                if differences:
                    elements.append(Paragraph(f"<b>{mat_type.replace('P', ' P').title()}:</b>", subheading_style))
                    
                    field_order = [
                        'card_use', 'card_gms', 'plastic_use', 'plastic_gms',
                        'metal_use', 'metal_gms', 'timber_use', 'timber_gms'
                    ]
                    material_data = [['Material Type', 'Document 1', 'Document 2']]
                    
                    for field in field_order:
                        if field in differences:
                            values = differences[field]
                            material_data.append([
                                field.replace('_', ' ').title(),
                                str(values['document_1']),
                                str(values['document_2'])
                            ])
                    
                    for field, values in differences.items():
                        if field not in field_order:
                            material_data.append([
                                field.replace('_', ' ').title(),
                                str(values['document_1']),
                                str(values['document_2'])
                            ])
                    
                    material_table = Table(material_data, colWidths=[2*inch, 2.5*inch, 2.5*inch])
                    material_table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f39c12')),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, 0), 10),
                        ('FONTSIZE', (0, 1), (-1, -1), 9),
                        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#fef5e7')),
                        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#d68910')),
                        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                        ('LEFTPADDING', (0, 0), (-1, -1), 8),
                        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
                    ]))
                    elements.append(material_table)
                    elements.append(Spacer(1, 0.1*inch))
    
    doc.build(elements)
    return data1, data2, output_file


def main():
    """Main execution function for document comparison."""
    
    print("\n" + "=" * 80)
    print("PRODUCT SPECIFICATION COMPARISON TOOL")
    print("=" * 80)
    
    # Convert schema
    schema = pydantic_to_json_schema(ProductSpecificationDocumentExtractionSchema)
    
    # Extract data from both documents
    print("\n[1/4] Extracting data from Document 1...")
    data1 = extract_document_data(PDF_FILES['document_1'], schema)
    print(json.dumps(data1, indent=2, default=str))
    
    print("\n[2/4] Extracting data from Document 2...")
    data2 = extract_document_data(PDF_FILES['document_2'], schema)
    print(json.dumps(data2, indent=2, default=str))
    
    # Create temporary extract response objects for compatibility
    class ExtractResponse:
        def __init__(self, data):
            self.data = {'extraction': data}
        def model_dump(self):
            return self.data
    
    extract_response_01 = ExtractResponse(data1)
    extract_response_02 = ExtractResponse(data2)
    
    # Generate LLM analysis
    print("\n[3/4] Generating LLM analysis...")
    try:
        llm_response = get_llm_comparison(data1, data2)
        print(llm_response)
        llm_analysis = json.loads(llm_response)
    except json.JSONDecodeError as e:
        print(f"Warning: Could not parse LLM analysis: {e}")
        llm_analysis = {}
    
    # Generate PDF report
    print("\n[4/4] Generating PDF comparison report...")
    data1, data2, pdf_file = generate_pdf_comparison_report(
        extract_response_01,
        extract_response_02,
        llm_analysis,
        output_file=OUTPUT_FILES['pdf']
    )
    
    print("\n" + "=" * 80)
    print("REPORT GENERATION COMPLETED")
    print("=" * 80)
    print(f"✓ Text report: {OUTPUT_FILES['text']}")
    print(f"✓ PDF report:  {OUTPUT_FILES['pdf']}")
    print("=" * 80)


if __name__ == "__main__":
    main()




