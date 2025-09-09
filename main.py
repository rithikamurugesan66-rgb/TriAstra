# AI Medical Prescription Verification System
# Using Granite-3.2 from Hugging Face and Gradio Interface
# Optimized for Google Colab deployment

# Install required packages (run this cell first in Colab)
"""
!pip install transformers torch gradio accelerate bitsandbytes
!pip install datasets evaluate
!pip install huggingface_hub
"""

import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import json
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class MedicalPrescriptionVerifier:
    def __init__(self):
        """Initialize the Medical Prescription Verification System"""
        self.model_name = "ibm-granite/granite-3.2-3b-instruct"
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.load_model()
        
        # Medical knowledge base for verification
        self.drug_interactions = {
            "warfarin": ["aspirin", "ibuprofen", "acetaminophen"],
            "metformin": ["alcohol", "contrast_dye"],
            "digoxin": ["quinidine", "verapamil", "amiodarone"],
            "lithium": ["nsaids", "ace_inhibitors", "diuretics"]
        }
        
        self.contraindications = {
            "pregnancy": ["warfarin", "ace_inhibitors", "statins"],
            "kidney_disease": ["metformin", "nsaids"],
            "liver_disease": ["acetaminophen", "statins"],
            "heart_failure": ["nsaids", "calcium_channel_blockers"]
        }
        
    def load_model(self):
        """Load Granite-3.2 model from Hugging Face"""
        try:
            print("Loading Granite-3.2 model...")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Load model with optimization for Colab
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                load_in_8bit=True  # Memory optimization
            )
            
            # Create pipeline
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
            print("Model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            # Fallback to a smaller model if Granite fails
            self.model_name = "microsoft/DialoGPT-medium"
            self.pipeline = pipeline("text-generation", model=self.model_name)
            
    def extract_prescription_info(self, prescription_text):
        """Extract key information from prescription text"""
        info = {
            "medications": [],
            "dosages": [],
            "frequencies": [],
            "patient_conditions": [],
            "allergies": [],
            "warnings": []
        }
        
        # Extract medications (simplified pattern matching)
        med_pattern = r'\b([A-Z][a-z]+(?:in|ol|ide|ine|ate|um)?)\b'
        medications = re.findall(med_pattern, prescription_text.lower())
        info["medications"] = list(set(medications))
        
        # Extract dosages
        dosage_pattern = r'\b(\d+(?:\.\d+)?)\s*(mg|g|ml|mcg|units?)\b'
        dosages = re.findall(dosage_pattern, prescription_text.lower())
        info["dosages"] = [f"{dose[0]} {dose[1]}" for dose in dosages]
        
        # Extract frequencies
        freq_pattern = r'\b(once|twice|three times|daily|weekly|monthly|every \d+ hours?)\b'
        frequencies = re.findall(freq_pattern, prescription_text.lower())
        info["frequencies"] = list(set(frequencies))
        
        return info
        
    def check_drug_interactions(self, medications):
        """Check for potential drug interactions"""
        interactions = []
        
        for med1 in medications:
            med1_lower = med1.lower()
            if med1_lower in self.drug_interactions:
                for med2 in medications:
                    med2_lower = med2.lower()
                    if med2_lower in self.drug_interactions[med1_lower]:
                        interactions.append(f"⚠️ Interaction: {med1} + {med2}")
                        
        return interactions
        
    def check_contraindications(self, medications, conditions):
        """Check for contraindications based on patient conditions"""
        contraindications = []
        
        for condition in conditions:
            condition_lower = condition.lower()
            if condition_lower in self.contraindications:
                for med in medications:
                    med_lower = med.lower()
                    if med_lower in self.contraindications[condition_lower]:
                        contraindications.append(f"🚫 Contraindication: {med} with {condition}")
                        
        return contraindications
        
    def generate_verification_prompt(self, prescription_info):
        """Generate a structured prompt for the AI model"""
        prompt = f"""You are a medical AI assistant specializing in prescription verification. 
Please analyze the following prescription information and provide a comprehensive verification report.

PRESCRIPTION DETAILS:
- Medications: {', '.join(prescription_info['medications'])}
- Dosages: {', '.join(prescription_info['dosages'])}
- Frequencies: {', '.join(prescription_info['frequencies'])}

Please verify:
1. Are the dosages within safe therapeutic ranges?
2. Are there any potential drug interactions?
3. Is the frequency appropriate for each medication?
4. Are there any red flags or safety concerns?
5. Provide recommendations for improvement if any.

Verification Report:"""

        return prompt
        
    def verify_prescription(self, prescription_text, patient_conditions="", allergies=""):
        """Main verification function"""
        try:
            # Extract prescription information
            prescription_info = self.extract_prescription_info(prescription_text)
            
            # Parse patient conditions and allergies
            conditions_list = [c.strip() for c in patient_conditions.split(',') if c.strip()]
            allergies_list = [a.strip() for a in allergies.split(',') if a.strip()]
            
            # Check for interactions and contraindications
            interactions = self.check_drug_interactions(prescription_info['medications'])
            contraindications = self.check_contraindications(prescription_info['medications'], conditions_list)
            
            # Generate AI verification using Granite model
            prompt = self.generate_verification_prompt(prescription_info)
            
            # Get AI response
            if self.pipeline:
                ai_response = self.pipeline(
                    prompt,
                    max_length=512,
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id if self.tokenizer else None
                )
                ai_analysis = ai_response[0]['generated_text'].replace(prompt, '').strip()
            else:
                ai_analysis = "AI model temporarily unavailable. Using rule-based verification only."
            
            # Compile verification report
            report = self.compile_verification_report(
                prescription_info, interactions, contraindications, 
                ai_analysis, conditions_list, allergies_list
            )
            
            return report
            
        except Exception as e:
            return f"Error during verification: {str(e)}"
            
    def compile_verification_report(self, prescription_info, interactions, 
                                  contraindications, ai_analysis, conditions, allergies):
        """Compile comprehensive verification report"""
        
        report = f"""
# 🏥 MEDICAL PRESCRIPTION VERIFICATION REPORT
*Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*

## 📋 EXTRACTED PRESCRIPTION INFORMATION
**Medications Identified:** {', '.join(prescription_info['medications']) or 'None detected'}
**Dosages Found:** {', '.join(prescription_info['dosages']) or 'None detected'}
**Frequencies:** {', '.join(prescription_info['frequencies']) or 'None detected'}

## 🤖 AI ANALYSIS (Granite-3.2)
{ai_analysis}

## ⚠️ SAFETY CHECKS

### Drug Interactions:
"""
        
        if interactions:
            for interaction in interactions:
                report += f"- {interaction}\n"
        else:
            report += "✅ No known drug interactions detected\n"
            
        report += "\n### Contraindications:\n"
        if contraindications:
            for contraindication in contraindications:
                report += f"- {contraindication}\n"
        else:
            report += "✅ No contraindications detected\n"
            
        report += f"""
## 👤 PATIENT INFORMATION
**Conditions:** {', '.join(conditions) or 'None specified'}
**Allergies:** {', '.join(allergies) or 'None specified'}

## 🎯 RECOMMENDATIONS
1. **Always consult with a licensed healthcare provider**
2. **Double-check dosages against standard references**
3. **Monitor for side effects and interactions**
4. **Consider patient-specific factors**

## ⚠️ DISCLAIMER
This verification is for educational purposes only and should not replace professional medical advice. 
Always consult with qualified healthcare professionals for prescription verification and medical decisions.
        """
        
        return report

# Initialize the verifier
print("Initializing Medical Prescription Verifier...")
verifier = MedicalPrescriptionVerifier()

# Create Gradio interface
def gradio_interface(prescription_text, conditions, allergies):
    """Gradio interface function"""
    if not prescription_text.strip():
        return "Please enter a prescription to verify."
    
    return verifier.verify_prescription(prescription_text, conditions, allergies)

# Create the Gradio app
def create_gradio_app():
    """Create and configure Gradio interface"""
    
    # Custom CSS for medical theme
    css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .medical-header {
        background: linear-gradient(90deg, #2c3e50, #3498db);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        text-align: center;
    }
    """
    
    with gr.Blocks(css=css, title="AI Medical Prescription Verifier") as app:
        gr.HTML("""
        <div class="medical-header">
            <h1>🏥 AI Medical Prescription Verification System</h1>
            <p>Powered by IBM Granite-3.2 & Hugging Face | Educational Use Only</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### 📝 Enter Prescription Information")
                
                prescription_input = gr.Textbox(
                    label="Prescription Text",
                    placeholder="Enter the complete prescription text here...\nExample: Metformin 500mg twice daily, Lisinopril 10mg once daily",
                    lines=8,
                    info="Copy and paste or type the prescription details"
                )
                
                conditions_input = gr.Textbox(
                    label="Patient Conditions",
                    placeholder="diabetes, hypertension, kidney disease",
                    info="Enter patient medical conditions separated by commas"
                )
                
                allergies_input = gr.Textbox(
                    label="Known Allergies",
                    placeholder="penicillin, sulfa drugs, latex",
                    info="Enter known allergies separated by commas"
                )
                
                verify_btn = gr.Button("🔍 Verify Prescription", variant="primary", size="lg")
                
            with gr.Column(scale=3):
                gr.Markdown("### 📊 Verification Report")
                
                output = gr.Markdown(
                    value="Enter prescription details and click 'Verify Prescription' to get started.",
                    line_breaks=True
                )
        
        # Example prescriptions
        gr.Markdown("### 📚 Example Prescriptions to Try")
        
        examples = [
            [
                "Metformin 500mg twice daily with meals\nLisinopril 10mg once daily in morning\nSimvastatin 20mg once daily at bedtime",
                "Type 2 Diabetes, Hypertension, High Cholesterol",
                "None known"
            ],
            [
                "Warfarin 5mg daily\nIbuprofen 400mg as needed for pain\nDigoxin 0.25mg daily",
                "Atrial Fibrillation, Arthritis",
                "Penicillin"
            ],
            [
                "Amoxicillin 500mg three times daily\nAcetaminophen 650mg every 6 hours as needed",
                "Upper respiratory infection",
                "Sulfa drugs"
            ]
        ]
        
        gr.Examples(
            examples=examples,
            inputs=[prescription_input, conditions_input, allergies_input],
            outputs=output,
            fn=gradio_interface,
            cache_examples=False
        )
        
        # Event handlers
        verify_btn.click(
            fn=gradio_interface,
            inputs=[prescription_input, conditions_input, allergies_input],
            outputs=output
        )
        
        # Add footer with disclaimers
        gr.HTML("""
        <div style="margin-top: 30px; padding: 20px; background-color: #f8f9fa; border-radius: 10px; border-left: 4px solid #e74c3c;">
            <h4>⚠️ Important Medical Disclaimers</h4>
            <ul>
                <li><strong>Educational Purpose Only:</strong> This tool is for educational and research purposes only</li>
                <li><strong>Not Medical Advice:</strong> Results should not be used as a substitute for professional medical advice</li>
                <li><strong>Always Consult Professionals:</strong> Consult qualified healthcare providers for prescription verification</li>
                <li><strong>AI Limitations:</strong> AI models may have errors or limitations in medical knowledge</li>
            </ul>
        </div>
        """)
    
    return app

# Launch the application
if __name__ == "__main__":
    print("Creating Gradio interface...")
    app = create_gradio_app()
    
    # Launch with Colab-friendly settings
    print("Launching AI Medical Prescription Verification System...")
    app.launch(
        share=True,  # Creates public link for Colab
        debug=False,
        show_error=True,
        server_port=7860,
        server_name="0.0.0.0"  # Allow external access in Colab
    )
