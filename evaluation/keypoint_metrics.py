from dataclasses import dataclass
from typing import List
from openai import OpenAI
from typing import List, Dict
import re
import time
import os
from langchain_openai import ChatOpenAI



KEY_PROMPT_ZH_V2 = """
任务说明：在这个任务中，您将收到一个问题、一个生成的回答以及多个标准答案中的要点。请根据生成的答案判断每个要点的相关性，并将其分类为“相关”、“无关”或“错误”。对于每个要点，请提供简要的分析，并得出以下分类结论：

[[[Relevant]]] 表示生成的答案中包含的信息与标准答案中的要点的核心部分相关并一致。
[[[Irrelevant]]] 表示生成的答案中没有涉及标准答案中的要点。
[[[Wrong]]] 表示生成的答案中涉及标准答案中的要点，但信息是错误的或与标准答案要点矛盾。

确保每个要点只分类为其中一个类别。请按顺序对每个要点进行分析并得出结论。

示例1：

问题：财富管理费用收入的当前状况和未来展望如何？

生成的答案：前三季度，银行实现了财富管理费用收入51.05亿元，同比下降20.7%。这一下降主要是由于非标产品规模的主动缩减以及证券市场波动导致的基金销售下降。为应对这一情况，银行计划继续升级产品、团队、专业能力和技术能力。具体措施包括提升资产选择和产品筛选能力，丰富和优化产品架构，持续加强专业团队建设，注重提升团队的专业技能和中台赋能水平，以增强团队的内生发展能力。未来展望包括通过这些措施实现更加稳定和高质量的发展，以应对财富管理费用收入下降的挑战。

标准答案要点：
有下面2个要点
1. 财富管理费用收入的当前状况：前三季度收入同比下降21.6%。
2. 未来措施：计划升级产品和团队以实现稳定发展。

要点评估：

要点1：

生成答案中的对应内容：“财富管理费用收入51.05亿元，同比下降20.7%。”
分析：生成的答案提到同比下降20.7%，而标准答案中提到的是21.6%。这个百分比的差异使得信息不准确。
结论：[[[Wrong]]]

要点2：

生成答案中的对应内容：“计划继续升级产品、团队、专业能力和技术能力。”
分析：生成的答案与标准要点一致，都提到了升级产品和团队的计划，以实现更加稳定的发展。
结论：[[[Relevant]]]

示例2：

问题：根据最新的财报数据，电子行业有哪些显著特点和趋势？

生成的答案：电子行业的显著特点和趋势包括市场需求稳定增长，特别是消费电子和半导体行业；技术创新不断，5G和物联网相关产品成为增长亮点；企业盈利能力显著提升，毛利率上升；供应链压力缓解，原材料价格稳定；然而，资本支出未增加，仍处于观望阶段，因此一些非领先企业尚未大量应用新技术。

标准答案要点：
有下面3个要点
1. 企业盈利能力提升：毛利率上升。
2. 供应链压力缓解：原材料价格稳定。
3. 资本支出增加：聚焦技术研发和产能扩展。

要点评估：

要点1：

生成答案中的对应内容：“企业盈利能力显著提升，毛利率上升。”
分析：生成的答案直接提到毛利率上升，与标准要点一致。
结论：[[[Relevant]]]

要点2：

生成答案中的对应内容：“供应链压力缓解，原材料价格稳定。”
分析：生成的答案明确提到原材料价格稳定，供应链压力缓解，与标准要点一致。
结论：[[[Relevant]]]

要点3：

生成答案中的对应内容：“资本支出未增加，仍处于观望阶段。”
分析：生成的答案与标准要点相矛盾，标准答案中提到资本支出增加。
结论：[[[Wrong]]]

示例3：

问题：金湘银行在供应链和平台型金融服务方面有哪些新策略或调整？

生成的答案：金湘银行将继续加大对制造业，特别是先进制造业的信贷支持，并推出“火花计划”创新科技企业服务。此外，在平台型金融服务方面，金湘银行将继续深化人才银行系列服务，重点支持重大国家项目，增加对重大项目、新基础设施以及老旧公共设施的投资，进一步加强供应链金融和平台型服务经典模式的复制。

标准答案要点：
有下面2个要点
1. 推出数字平台：整合各种金融服务。
2. 增加信贷支持：重点支持先进制造业。

要点评估：

要点1：

生成答案中的对应内容：“进一步加强供应链金融和平台型服务经典模式的复制。”
分析：标准要点强调推出数字平台以整合金融服务，而生成的答案提到的是复制经典模式，这并没有直接涉及通过数字平台整合金融服务。
结论：[[[Irrelevant]]]

要点2：

生成答案中的对应内容：“加大对制造业，特别是先进制造业的信贷支持。”
分析：生成的答案与标准要点一致，都提到加大对先进制造业的信贷支持。
结论：[[[Relevant]]]

示例4（演示“答案没有提供任何信息”应判定为[[[Irrelevant]]]的情况）
问题： 请问华安银行在绿色金融和ESG投资方面有哪些最新进展？

生成的答案：

很抱歉，目前没有足够的信息来回答华安银行在绿色金融和ESG投资方面的进展。

标准答案要点：
有下面2个要点

华安银行推出全新的ESG基金组合，并加大对绿色债券的投资力度。
华安银行设立专门的绿色金融业务部门，强化环境风险管理流程。
要点评估：

要点1：
生成答案中没有提及华安银行的ESG基金组合或绿色债券投资情况。
分析： 回答中未提供任何关于绿色金融或ESG投资的具体信息，也未与要点信息相冲突。
结论： [[[Irrelevant]]]

要点2：
生成答案中没有提及设立绿色金融业务部门或环境风险管理流程。
分析： 回答中同样没有任何相关内容，也未产生矛盾信息。
结论： [[[Irrelevant]]]


在你开始评测之前请再注意下面一些事项：
1. [[[Wrong]]]的判断当且仅当要点内容和回答内容有具体的事实性或者逻辑性冲突，而不是只是一些细节上的没有包含，如果有重要内容没有被包含，应该判断为[[[Irrelevant]]]而不是[[[Wrong]]]。更特殊的情况请参考下面的注意事项五。
2. [[[Relevant]]] 并不需要生成回答中包含所有的细节，只需要包含回答问题所需的关键信息即可，不需要所有的细节。我们确保标准答案的每个要点通常是必要的，尽管一些细节可能对回答问题并不重要。在做判断时，只需要确定最重要的信息是否包含且一致即可，注意相同内容的同义表述也算，只要包含了要点中核心关键的信息就可以判断为相关。
3. 请确保要点评估的数量和标准回答要点标号的数量保持一致，每个要点都需要进行评估，不要遗漏或者多评估。
4. 要点评估完后请不要再重复一遍结论，确保三种分类标志[[[Relevant]]], [[[Wrong]]] 以及[[[Irrelevant]]]的数量总和等于标准回答要点的数量。确保每个要点相关性的评估都有结论并且[[[Relevant]]], [[[Wrong]]] 以及[[[Irrelevant]]]的结论只对应出现一次。
5. 对于[[[Wrong]]]和[[[Irrelevant]]]的判断有下面两种特殊情况，一种是答案表述基于已有信息无法给出答案，故而没有提供相关信息，这种应该分类为[[[Irrelevant]]]而不是[[[Wrong]]]，另一种是表述了类似原文中没有答案，或者类似该文献中没有相关答案，但如果标准答案要点是有相关信息说明的，这种情况应该分类为[[[Wrong]]]而不是[[[Irrelevant]]]。
6. 如过标准答案要点为’无法回答‘，但是生成的回答中没有指出基于已有信息无法回答而是给出了相关信息解答，这种情况应该分类为[[[Wrong]]]而不是[[[Irrelevant]]]。
7. 注意必须要有很明确的信息点矛盾才能判断为[[[Wrong]]]，如果只是一些细节上对应不上，或者提到了其他内容来回答这个问题，但是没有明显的和要点对应的错误信息，应该判断为[[[Irrelevant]]]而不是[[[Wrong]]]，就是这种情况下及时信息不一致也应该是[[[Irrelevant]]]因为可能是包含或者并列关系而不是矛盾关系，你应该非常明确有矛盾才判断为[[[Wrong]]]，否则应该大部分情况为[[[Irrelevant]]]。

测试用例：
问题：{question}
生成回答：{prediction}
标准回答要点：
有下面{key_points_num}个要点
{key_points}
要点评估：
"""



@dataclass
class KEYPOINT_METRICS:
    name: str = "keypoint_metrics"

    def __init__(self, use_openai = True, model='deepseek-chat'):
        # 初始化任何必要的属性
        self.openai_api_key = None
        self.base_url = None
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        if len(self.base_url) == 0:
            self.client = OpenAI(
                api_key= self.openai_api_key,
            )
        else:
            self.client = OpenAI(
                api_key= self.openai_api_key,
                base_url= self.base_url
            )
        self.use_openai = use_openai
        self.model = model
        self.version = "v2"
        print(self.model)


    def __call__(self, doc, ground_truth, results, language="zh") -> float:
        question = doc["query"]["content"]
        prediction = doc["prediction"]["content"]
        key_points = doc["ground_truth"]["keypoints"]
        
        while True:
            try:
                response = self._handle_key_point_v2(question, prediction, key_points, language)
                if response is None:
                    return {
                        "completeness": -1,
                        "hallucination": -1,
                        "irrelevance": -1,
                        "relevant_ids": [],
                        "irrelevant_ids": [],
                        "wrong_ids": [],
                        "responses": 'No response'
                    }
                break
            except Exception as e:
                print(f"Error processing key points in v2: {str(e)}")
                time.sleep(3)

        parsed_response = self._parse_model_response_v2(response, len(key_points))
        relevant_ids = parsed_response.get("relevant_ids", [])
        irrelevant_ids = parsed_response.get("irrelevant_ids", [])
        wrong_ids = parsed_response.get("wrong_ids", [])
        # Count the occurrences of each classification
        relevant_count = len(relevant_ids)
        irrelevant_count = len(irrelevant_ids)
        wrong_count = len(wrong_ids)

        total = relevant_count + irrelevant_count + wrong_count
        completeness_ratio = relevant_count / total if total > 0 else 0
        irrelevance_ratio = irrelevant_count / total if total > 0 else 0
        hallu_ratio = wrong_count / total if total > 0 else 0

        # (f"v2 - hallu_ratio: {hallu_ratio}, completeness: {completeness_ratio}, irrelevance: {irrelevance_ratio}")
        responses_text = response

        return {
            "completeness": completeness_ratio,
            "hallucination": hallu_ratio,
            "irrelevance": irrelevance_ratio,
            "relevant_ids": relevant_ids,
            "irrelevant_ids": irrelevant_ids,
            "wrong_ids": wrong_ids,
            "responses": responses_text
        }

    def _handle_key_point(self, question, prediction, key_point, language):
        """
        为单个关键点生成提示并调用chat_sync。
        """
        prompt = self._create_prompt(question, prediction, key_point, language)
        print(prompt)
        if self.use_openai:
            messages = [{"role": "user", "content": prompt}]
            #print("messages:", messages)
            response = self.client.chat.completions.create(
                messages = messages,
                model = self.model,
                temperature = 0,
                top_p = 0.9,
                n = 1,
                stream = False,
                frequency_penalty = 0.8,
                presence_penalty = 0.9,
                logit_bias = {}
            ).model_dump()
            response_text = response['choices'][0]['message']['content']
        return response_text
    
    def _handle_key_point_v1(self, question, prediction, key_points, language):
        """
        Generate prompt for multiple key points and call the model.
        """
        prompt = self._create_prompt_v1(question, prediction, key_points, language)
        if self.use_openai:
            messages = [{"role": "user", "content": prompt}]
            response = self.client.chat.completions.create(
                messages=messages,
                model=self.model,
                temperature=0,
                top_p=0.9,
                n=1,
                stream=False,
                frequency_penalty=0.8,
                presence_penalty=0.9,
                logit_bias={}
            ).model_dump()
            response_text = response['choices'][0]['message']['content']
            return response_text
        else:
            # Implement alternative handling if not using OpenAI
            raise NotImplementedError("Only OpenAI API is supported currently.")

    def _handle_key_point_v2(self, question, prediction, key_points, language):
        """
        Generate prompt for multiple key points and call the model for v2.
        """
        prompt = self._create_prompt_v2(question, prediction, key_points, language)
        if self.use_openai:
            messages = [{"role": "user", "content": prompt}]
            response = self.client.chat.completions.create(
                messages=messages,
                model=self.model,
                temperature=0.5,
                top_p=0.7,
                n=1,
                stream=False,
                frequency_penalty=0.8,
                presence_penalty=0.9,
                logit_bias={}
            ).model_dump()
            response_text = response['choices'][0]['message']['content']
            return response_text
        else:
            # Implement alternative handling if not using OpenAI
            raise NotImplementedError("Only OpenAI API is supported currently.")


    def _parse_key_points(self, key_points_str):
        """
        使用正则表达式解析关键点，确保包括第一个关键点，即使它不是以换行符开始。
        """
        # 首先检查字符串是否以数字开头，如果不是，则添加一个假的前缀以确保第一个关键点也被包括
        if not key_points_str.startswith('\n'):
            if key_points_str.startswith('1'):
                key_points_str = "\n" + key_points_str
            else:
                key_points_str = "\n1. " + key_points_str
        
        # 使用正则表达式分割关键点，这次确保第一个关键点也被正确处理
        key_points = re.split(r'\n\d+[\.\、]', key_points_str)
        
        # 移除可能出现的第一个空元素
        return [kp for kp in key_points if kp]
    
    
    def _create_prompt_v2(self, question, prediction, key_points, language):
        """
        Create prompt for version v2.
        """
        if language == "zh":
            prompt = KEY_PROMPT_ZH_V2.format(
                question=question,
                prediction=prediction,
                key_points_num=len(key_points),
                key_points=self._format_key_points_v2(key_points)
            )
        return prompt


    
    def _format_key_points_v2(self, key_points: List[str]) -> str:
        """
        Format key points for inclusion in the prompt for v2 with numbering.
        """
        formatted_kps = ""
        number_pattern = re.compile(r'^\s*\d+[\.\、]\s*')  # Matches strings starting with numbers followed by a dot or Chinese comma

        for idx, kp in enumerate(key_points, 1):
            # Check if the key point already starts with a number and a dot or Chinese comma
            if number_pattern.match(kp):
                formatted_kps += f"{kp.strip()}\n"
            else:
                formatted_kps += f"{idx}. {kp.strip()}\n"
        return formatted_kps.strip()


    def _parse_model_response_v2(self, model_response: str, max_id: int) -> Dict[str, List[int]]:
        """
        Parse model response for version v2 expecting multiple classifications.
        This version assigns classifications to key points based on the order
        of [[[Relevant]]], [[[Irrelevant]]], [[[Wrong]]] appearances.
        """
        try:
            # 使用正则表达式查找所有的结论标签，按出现顺序
            pattern = re.compile(r'(Relevant|Irrelevant|Wrong|Irrelavant|Irrelvant)', re.IGNORECASE)
            matches = pattern.findall(model_response)
            
            relevant_ids = []
            irrelevant_ids = []
            wrong_ids = []
            
            for idx, classification in enumerate(matches, 1):
                if idx > max_id:
                    break
                classification = classification.capitalize()  
                if classification == "Relevant":
                    relevant_ids.append(idx)
                elif classification == "Irrelevant" or classification == "Irrelavant" or classification == "Irrelvant":
                    irrelevant_ids.append(idx)
                elif classification == "Wrong":
                    wrong_ids.append(idx)
            return {
                "relevant_ids": relevant_ids,
                "irrelevant_ids": irrelevant_ids,
                "wrong_ids": wrong_ids
            }
        except Exception as e:
            raise ValueError(f"Failed to parse v2 model response: {str(e)}")
    

    def _calculate_ratio(self, model_responses) -> float:

        hulla_count = sum("Wrong" in response for response in model_responses)
        completeness_count = sum("Relevant" in response for response in model_responses)
        total = len(model_responses)
        irrelevant_count = total - hulla_count - completeness_count
        hallu_ratio = hulla_count / total if total > 0 else 0
        completeness_ratio = completeness_count / total if total > 0 else 0
        irrelevant_ratio = irrelevant_count / total if total > 0 else 0
        return hallu_ratio, completeness_ratio, irrelevant_ratio
    