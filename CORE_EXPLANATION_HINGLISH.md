# ML-Based Hand Gesture Control

## Project kya hai aur kyun banaya?

Socho presentation ke time laptop table par thoda door hai. Aap video pause karna, volume kam karna, ya screen par koi item select karna chahte ho. Normally aap mouse, keyboard ya touchpad use karoge. Is project mein webcam haath ki movement dekhta hai aur Windows par us movement ko cursor, click, scroll ya media action mein convert karta hai. Is tarah computer aur insaan ke beech **touchless human-computer interaction (HCI)** hota hai.

**Presentation intro:** “Hamare project mein webcam haath ke 21 points detect karta hai. Hum fingers ki position aur gesture hold time se intended action decide karte hain. Cursor ko smooth rakhne ke liye One Euro filter, safe operation ke liye arm/disarm, aur guidance ke liye local Help Assistant use hota hai.”

## Milestone 1 se 6 tak kya build hua?

| Milestone | Simple explanation |
| --- | --- |
| 1 | Webcam video, hand skeleton, yellow palm marker aur side panel se tracking ko screen par dikhaya. |
| 2 | Cropped hand images classify karne wala pretrained ONNX model integrate karke hybrid approach explore ki. |
| 3 | Haath ki movement aur hold time ko Windows mouse actions mein badla. Cursor smoothing, drag-and-drop, scroll aur release safety add ki. |
| 4 | Har frame mein landmark-based control ko refine kiya aur right click, media commands, Help aur emergency stop behavior improve kiya. |
| 5 | Help mein searchable guide, live session events, source citations, aur 3.5-second hand demos add kiye. |
| 6 | Laptop benchmark, result report, automated evaluation tests, aur double-click Windows launcher banaya. |

## Pipeline step by step

1. **Webcam frame.** OpenCV camera se image leta hai aur horizontal mirror karta hai. Haath right le jaane par preview mein bhi movement right dikhai deti hai.
2. **MediaPipe landmarks.** Pretrained `hand_landmarker.task` ek haath ke 21 landmarks deta hai. Point 0 wrist hai, 4 thumb tip, 8 index tip, 9 middle finger ka base, aur 12 middle tip hai. Image landmarks camera frame mein position batate hain. World landmarks 3D finger shape compare karne mein help karte hain. Palm center wrist aur chaar finger bases ka average hai.
3. **Pose classification.** Geometric rules wrist se middle finger ke base ki direction ko haath ka reference banate hain. Isse fingers seedhi hain ya curled, ye tilted hand mein bhi decide karna aasaan hota hai. Pinch ke liye finger gap ko palm length se divide karte hain, taaki camera ke paas ya door hone par comparison proportion mein rahe. Milestone 2 ka ONNX approach cropped image se label aur confidence predict karta tha. Current live path MediaPipe Hand Landmarker aur geometric rules use karta hai. `gesture_recognizer.task` aur retained ONNX classifier live preview se wired nahi hain.
4. **Pose se action.** Pose batata hai is frame mein haath kis shape mein hai. State machine pichhle frames aur elapsed time dekhkar action decide karti hai. Thumb-index pinch ka shape same hai, lekin jaldi release karne se click aur 0.35 s tak hold karne se drag start hota hai.
5. **Cursor mapping aur smoothing.** Camera mein ek rectangle draw hota hai. Us box ke andar palm movement Windows virtual desktop ke pixels se map hoti hai, aur box ke edges par cursor desktop boundary tak pahunchta hai. Yellow dot detected palm ko dikhata hai. Free cursor motion par One Euro filter slow movement mein chhota sensor shake dabaata hai aur fast movement mein response badhata hai. Example mein palm steady rakhne par landmark thoda left-right badal sakta hai. Filter us chhoti change ko soften karta hai, jabki intentional sweep ko jaldi follow karta hai.
6. **Windows action.** Armed mode mein `MouseControl` pynput se cursor move, click, button press/release, wheel ya media key bhejta hai. Safe mode mein preview aur Help chal sakte hain. Input permission controller ke armed flag se decide hoti hai.
7. **Feedback aur Help.** Preview pose, timer aur state dikhata hai. Program important events memory mein store karta hai. Help question poochhne par assistant guide aur recent event se explanation la sakta hai.

## Nau gesture entries

Open palm ki ek entry mein cursor movement aur Play/Pause dono hain. Thumb-index pinch ke quick release aur hold ko alag entries mein dikhaya hai, kyunki unke steps aur outcomes alag hain.

| # | Gesture | Kaise karna hai aur kya hoga |
| --- | --- | --- |
| 1 | Open palm, move ya steady hold | Saari fingers aur thumb kholkar palm move karo to cursor move hoga. Palm ko 2.0 s tak starting point ke paas steady rakho to Play/Pause toggle hoga. Countdown 0.35 s ke baad dikhega. Repeat ke liye pose badlo ya steady area se bahar jao. |
| 2 | Thumb + index quick pinch | Thumb aur index tips paas lao aur 0.35 s se pehle release karo. Left click hoga. Paas mein jaldi do clicks karne par target same rehta hai, jo Windows double-click ko stable banata hai. |
| 3 | Thumb + index hold | Wahi pinch 0.35 s tak rakho. Left button hold ho jaata hai. Pinch banaye rakhkar hand move karo, phir pinch kholkar drop karo. Drag current cursor position se start hota hai. |
| 4 | Thumb + middle pinch | Middle fingertip ko thumb ke paas lao aur 0.40 s se pehle clean release karo. Right click hoga. Fist, tracking loss ya doosre pinch mein direct switch clean release ke liye valid nahi hai. |
| 5 | Two-finger V | Index aur middle seedhe rakho, ring aur little finger curl karo. Teen matching frames ke baad V confirm hota hai. Upar/neeche movement vertical scroll, side movement horizontal scroll karti hai. |
| 6 | L-shape | Index upar aur thumb bahar rakho, baaki fingers curl karo. 0.10 s hold ke baad cursor pause hota hai. Index tip upar le jaane se volume badhta hai, neeche se kam hota hai. Sideways movement ko volume change ke liye ignore kiya jaata hai. |
| 7 | Thumbs down | Fingers curl karke thumb neeche point karo aur 0.50 s steady hold karo. Mute toggle hoga. Dobara toggle ke liye open palm ya point se reset karo aur 1.20 s cooldown complete hone do. |
| 8 | Four-finger Help | Chaar fingers seedhi rakho aur thumb andar tuck karo. 0.45 s steady hold se Help toggle hota hai. Gesture ka 1.20 s cooldown hai. Help armed aur safe dono modes mein kaam karta hai. |
| 9 | Closed fist | Chaar fingers curl aur thumb inward rakho. Armed mode mein 2.5 s hold par system disarm ho jaata hai aur held mouse button release hota hai. Ye emergency stop hai. |

**Hysteresis ka simple example.** Pinch start hone ke liye tip gap **0.41 palm length se kam** chahiye. Start hone ke baad gap **0.47 tak** jaaye to pinch hold rehta hai. Agar gap 0.40 se 0.44 hua, chhoti finger movement ke baad bhi drag hold rahega. Gap 0.47 se upar jaane par pinch exit hota hai. Pinch ke time cursor par lagbhag 15% palm movement apply hoti hai, aur quick click ke baad motion 80 ms mein smoothly recover hoti hai.

### Hotkeys aur safety

| Key ya situation | Result |
| --- | --- |
| **Space** | Focused preview mein input arm/disarm. Default launch safe mode mein hota hai. |
| **H** | Help kholta ya band karta hai. Question editor active ho to H, Space aur Q normal text keys ki tarah handle hote hain. |
| **Esc** | Input stop aur preview exit, editor active hone par bhi. |
| **Q** / window close | Q editor inactive hone par exit karta hai. Window close bhi cleanup chalata hai. |
| **Ctrl+Alt+S** | Kisi aur window par focus ho tab bhi turant disarm aur held button release. Preview open rehta hai. |
| **Tracking loss** | Pehli missing hand frame par held left button release aur pending click cancel. System armed reh sakta hai. Hand wapas laayein, pinch kholein, phir naya pinch karein. |

Fist countdown short landmark flicker handle kar sakta hai, maximum teen ambiguous frames aur 150 ms ki grace window ke andar. Drag release ke liye ye wait nahi hota. Example mein aap file drag kar rahe ho aur haath camera frame se bahar chala gaya. Program usi missing frame par left button release karta hai, isliye mouse button continuously held state mein nahi rehta.

## Live RAG Assistant aur animation

- **Session memory.** `LiveEventLog` last 50 important events rakhta hai. Event mein name, time aur detail hota hai. Example mein camera ne hand kho diya to `tracking_lost_release` record ho sakta hai.
- **Guide search.** Assistant `knowledge/gesture_guide.md` aur `knowledge/troubleshooting.md` ke sections search karta hai. TF-IDF informative words aur word pairs ko weight deta hai. Cosine similarity question aur section ki word patterns compare karti hai. “Why did my drag drop?” query ke liye drag aur tracking-loss sections relevant ho sakte hain.
- **Answer aur citation.** Assistant matching guide text se answer banata hai aur file/heading cite karta hai. Relevant session event mila to uski detail aur timestamp bhi dikhata hai. Ye local retrieval hai. Scikit-learn available ho to uska vectorizer use hota hai, aur sklearn absent ho to Python fallback.
- **Responsiveness.** Search background worker mein hoti hai. Preview completed response ko poll karta hai, isliye har frame mein answer ke liye wait nahi karta. Animation joints ko time ke hisaab se move karke OpenCV par draw hoti hai. Example mein drag demo pinch, hold, move aur release show karta hai. Har demo 3.5 s ka hai. Ye pre-rendered video file se load nahi hota.
- **Demo kaise karein.** H dabao. **1** drag drop, **2** volume/mute, **3** emergency stop ka preset question hai. **Enter** se custom question likho aur submit karo, **Backspace** se edit karo. Empty Enter editor se bahar aata hai. **Tab** matched animation replay karta hai.

## File-by-file breakdown

| File | Team ko kaise samjhayen |
| --- | --- |
| `src/__init__.py` | Python ko `src` package ke roop mein identify karata hai. |
| `src/preview.py` | Main app. Camera, drawing, keyboard shortcuts, window aur Help panel ko connect karta hai. |
| `src/tracking.py` | MediaPipe frame processing aur landmark reading. Ismein separate palm smoother aur hand-crop helper bhi hain. |
| `src/gestures.py` | Hand pose rules, pinch thresholds, hold timers, cursor filter, aur gesture state. |
| `src/os_control.py` | Actual Windows cursor, click, drag, wheel aur media control. Armed check aur safety release yahin handle hoti hai. |
| `src/pose_model.py` | Purana ONNX comparison module. Hand crop ko prepare karke label, confidence aur inference time deta hai. |
| `src/live_events.py` | Recent 50 important events ko memory mein rakhta hai. |
| `src/rag_assistant.py` | Guide search, live event matching, source citation, aur background response. |
| `src/gesture_animator.py` | OpenCV se hand skeleton, movement, arrows aur progress ring draw karta hai. |
| `knowledge/gesture_guide.md` | Commands aur shortcuts ka user guide. |
| `knowledge/troubleshooting.md` | Drag drop, emergency stop, steady palm aur camera box ke common questions. |
| `scripts/evaluate_metrics.py` | Fixed synthetic frames replay karke jitter, speed, false triggers aur drag results measure karta hai. |
| `tests/test_os_control.py` | Cursor, mouse buttons, click/drag/scroll aur safe release check karta hai. |
| `tests/test_media_controls.py` | Media, Help, landmark poses aur timing behavior verify karta hai. |
| `tests/test_rag_assistant.py` | Search, event citations, background worker, editor aur demos check karta hai. |
| `tests/test_evaluation.py` | Benchmark metrics aur report output validate karta hai. |
| `run_demo.bat` | Setup ke baad double-click se project ke virtual environment mein preview kholta hai. |
| `EVALUATION_REPORT.md` | Laptop par measured results aur workload details. |
| `README.md` | Installation, launch, gesture cheat sheet, Help aur benchmark commands. |
| `requirements.txt` | Project ki Python libraries ki list. |
| `.gitignore` | Local environment, model weights aur generated Python cache jaise files ko Git se exclude karta hai. |

## Evaluation numbers ka simple matlab

| Test | Result | Viva mein kaise bolein |
| --- | --- | --- |
| Cursor jitter, 200 stationary frames | **5.272 px → 1.930 px RMS, 63.39% reduction** | “Fixed target se cursor kitna hil raha tha, woh pixels mein measure kiya. One Euro filter ke baad error kaafi kam hua.” |
| Control speed, 1,000 frames | **0.210 ms p50 / 0.511 ms p95**, max 1.923 ms | “Prepared landmarks milne ke baad 95% ke aas-paas samples 0.511 ms ya usse kam mein process hue.” |
| Help response, 50 queries | **3.352 ms p50 / 4.263 ms p95**, max 4.660 ms | “Index pehle se ready tha. Query background worker ko dene se response milne tak ka time measure kiya.” |
| False positives | **0 triggers / 500 frames** | “Recorded synthetic sweeps, short rests, twitches aur quick fist/thumb passes ne koi accidental command nahi chalaya.” |
| Drag-and-drop | **50/50 passed** | “40 normal drops aur 10 tracking-loss scenarios mein expected movement aur clean release verify hua.” |
| Unittest suite | **44 passed** | “Mock device aur deterministic input se core behavior repeatably verify kiya.” |

RMS ka full form **root mean square** hai. Ismein har sample ka target se pixel error square hota hai, squares ka mean nikala jaata hai, phir square root lete hain. **p50** median hai aur **p95** woh time range batata hai jiske andar roughly 95% samples aate hain. Control timing synthetic landmarks se in-memory dispatch tak hai. Webcam capture, MediaPipe inference, display aur real Windows input delivery us timing ke bahar hain. Replay results us fixed workload ke liye hain.

## Top 10 viva questions

1. **Project ka main purpose kya hai?** Webcam aur hand gestures se Windows cursor, mouse aur media commands ko touchless control karna.
2. **MediaPipe kya output deta hai?** Har tracked hand ke 21 image aur 21 world landmark coordinates. Inse palm center aur fingers ki shape nikalte hain.
3. **Pretrained model aur geometric rules ka role kya hai?** MediaPipe model points detect karta hai. Geometric rules un points se pose decide karte hain. ONNX crop classification Milestone 2 ki comparison approach thi.
4. **Pinch distance palm length se divide kyun karte ho?** Haath camera ke paas ya door hone par apparent size badalta hai. Ratio se threshold hand ke size ke proportion mein rehta hai.
5. **Hysteresis kya hai?** Gesture enter aur release ke thresholds alag hain. Hamare pinch mein 0.41 entry aur 0.47 tak hold hai, taaki chhoti fluctuations se pose baar-baar flip na ho.
6. **Left click aur drag kaise alag hote hain?** Same thumb-index pinch jaldi release karo to click. 0.35 s tak valid pinch hold karo to button press aur drag start.
7. **One Euro filter ka fayda kya hai?** Slow/steady hand par jitter kam aur fast intentional movement par cursor zyada responsive rehta hai.
8. **Camera tracking lose ho jaaye to kya hoga?** Pehli missing frame par held left button release aur pending click cancel. Emergency ke liye global Ctrl+Alt+S ya 2.5-second fist bhi hai.
9. **RAG aur animation kaise kaam karte hain?** Background worker TF-IDF se local guide section search karta hai, recent matching event cite kar sakta hai, aur optional demo ID deta hai. OpenCV us ID ke joints ko time ke saath draw karta hai.
10. **Benchmark kya prove karta hai?** Fixed replay par 63.39% less cursor jitter, 0/500 accidental frames aur 50/50 drag trials mile. Response timings software ke measured paths ke liye hain.
