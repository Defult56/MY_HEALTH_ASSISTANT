import numpy as np
import random


class MY_HEALTH_ASSISTANT:
    def __init__(self):
        self.W1 = np.random.randn(3,4)
        self.W2 = np.random.randn(4,1)
        self.b1 = 0.0
        self.b2 = 0.0
        self.learning_rate = 0.1
    def sigmod(self,x):

        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, x):

        return x * (1 - x)

    def forward(self,inputs):

        self.inputs = inputs

        self.hidden_opinions = self.sigmod(np.dot(inputs,self.W1)+self.b1)

        finel_opinin = self.sigmod(np.dot(self.hidden_opinions,self.W2)+self.b2)

        return finel_opinin

    def train(self,inputs,target,epoch):
        for epoch in range(epoch):

            output = self.forward(inputs)

            error = target - output

            h1 = error * self.sigmoid_derivative(output)

            error_of_hidden_layer = h1.dot(self.W2.T)

            h2 = error_of_hidden_layer * self.sigmoid_derivative(self.hidden_opinions)

            self.W2 += self.hidden_opinions.T.dot(h1) * self.learning_rate
            self.W1 += self.inputs.T.dot(h2) * self.learning_rate

            self.b2 += np.sum(h1, axis=0, keepdims=True) * self.learning_rate
            self.b1 += np.sum(h2, axis=0, keepdims=True) * self.learning_rate    

    def save_memory(self):
        np.save("W1.npy",self.W1)
        np.save("W2.npy",self.W2)
        np.save("b1.npy",self.b1)
        np.save("b2.npy",self.b2)        
        print("💾 تم حفظ الذاكرة في ملفات .npy بنجاح!")

    def load_memory(self):
    
        try:
            
            self.W1 = np.load('W1.npy')
            self.W2 = np.load('W2.npy')
            self.b1 = np.load('b1.npy')
            self.b2 = np.load('b2.npy')
            print("🧠 تم استرجاع الذاكرة.. العقل جاهز للعمل بدون تدريب!")
            return True
        except FileNotFoundError:
            
            print("❌ لم يتم العثور على ذاكرة سابقة، يجب التدريب أولاً.")
            return False




values_list = []
results_list = []

for i in range(1200): 
    time = random.randint(10, 180)
    line = random.randint(1, 500) 
    err = random.randint(0, 10)
    
    if time > 150 or err >= 5 or (time > 100 and line < 40):
        trgt = 0 
    else:
        trgt = 1
    
    values_list.append([time/200.0, line/500.0, err/10.0])
    results_list.append([trgt])

values = np.array(values_list)
result = np.array(results_list)
#//////////////////////////////////////////////////////////////#


the_first_node = MY_HEALTH_ASSISTANT()


if not the_first_node.load_memory():
    print("⏳ جاري البدء في التدريب من الصفر...")

    the_first_node.train(values,result,5000)

    the_first_node.save_memory()

else:
    print("🚀 العقل جاهز فوراً بفضل الذاكرة المسترجعة!")



print("\n" + "="*40)
print("🚀 مساعدك الصحي الذكي جاهز للعمل!")
print("تحدث معي كأنني خبير بشري..")
print("="*40)

while True:
    print("\n--- أدخل بيانات جلسة العمل الحالية (أو اكتب 'q' للخروج) ---")
    
    user_input = input("⏳ كم دقيقة عملت حتى الآن؟: ")
    if user_input.lower() == 'q': break
    
    lines_input = input("💻 كم سطر كود كتبت (تقريباً)؟: ")
    errors_input = input("⚠️ كم عدد الأخطاء التي واجهتها؟: ")

    try:

        t = float(user_input)
        l = float(lines_input)
        e = float(errors_input)


        test_case = np.array([[t/200.0, l/500.0, e/10.0]])

       
        prediction = the_first_node.forward(test_case)
        confidence = prediction[0][0]

       
        print("\n" + "-"*30)
        if confidence > 0.5:
            print(f"✅ النتيجة: [ مـواصـلـة الـعـمـل ]")
            print(f"💡 نصيحة: تركيزك ممتاز (ثقة العقل: {confidence*100:.1f}%)")
        else:
            print(f"☕ النتيجة: [ اسـتـراحـة فـوراً ]")
            print(f"💡 نصيحة: مؤشرات التعب بدأت تظهر (ثقة العقل: {(1-confidence)*100:.1f}%)")
        print("-"*30)

    except ValueError:
        print("❌ خطأ: يرجى إدخال أرقام صحيحة أو 'q' للخروج.")

print("\n👋 شكراً لاستخدام المساعد الصحي.. حافظ على صحتك!")