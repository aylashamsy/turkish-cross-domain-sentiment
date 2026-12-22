# Türkçe konuşmacı notları

**Tahmini süre 13:26**  
Ana metin 1349 sözcükten oluşuyor. Dakikada 110 sözcük ve toplam 70 saniye duraklama payıyla hesaplandı. Süreye kısa sınıf soruları ve slayt geçişleri dahildir. Sondaki soru-cevap bölümü hariçtir.

Yalnızca konuşma metnini seslendirin. Her slaytın sonunda verilen süre, sunumun başlangıcından itibaren geçen toplam süredir.

## 1. Açılış

**Konuşma metni (0:36)**

Merhaba, bugün Türkçe film ve otel yorumlarıyla yaptığımız çalışmayı anlatacağız. Bir film yorumunu okurken hangi kelimelerden yola çıkarak izleyicinin filmi beğendiğini anlarız? Peki, aynı kelimeler bir otel yorumunda da işimize yarar mı? Önce iki farklı modelin alan değişince nasıl davrandığına bakacağız. Sonra da yeni alanda elimizde az sayıda örnek varsa daha önce eğittiğimiz bir modeli kullanmanın bize ne kazandırdığını göreceğiz.

**Sunum ipucu (0:36)**  
İlk sorudan sonra kısa bir ara verin.

**Kaynaklar**

- Proje raporu, I. ve V. bölümler. Kapak çizimi önceki sunumdan alınmıştır.

## 2. “Sessiz” iyi bir şey mi?

**Konuşma metni (0:49)**

İlk cümleyi birlikte okuyalım. “Film o kadar sessizdi ki konuşmaları duyamadım.” Sizce bu izleyici filmden memnun mu? Şimdi de diğer yoruma bakalım. “Oda o kadar sessizdi ki deliksiz uyudum.” Burada aynı özellik, iyi bir gece uykusunun sebebi.

Bizim için zorluk tam da bu. Model, film yorumlarında öğrendiği bir ipucunu otel yorumlarına taşıdığında yanılabilir. Üstelik her yorum için tek bir karar vermesi gerekiyor. Bu iki cümleyi konuyu anlatmak için biz yazdık. Birazdan göreceğimiz sonuçlar gerçek test kümelerinden geliyor.

**Sunum ipucu (1:25)**  
İlk cümleden sonra yanıt için dört saniye bekleyin.

**Kaynaklar**

- Proje raporu, III. bölüm. İki cümle de sunum için yazılmış örneklerdir.

## 3. Veri ve test ayrımı

**Konuşma metni (0:46)**

Humir veri kümesinde başlangıçta 53 bin 400 film yorumu ve 11 bin 600 otel yorumu vardı. Çelişkili etiketleri olan kayıtları, iki alanda da geçen yorumları ve kalan tekrarları çıkardık. Böylece elimizde 64 bin 383 yorum kaldı.

Her alanı kendi içinde eğitim, doğrulama ve test kümelerine ayırdık. Bunu yaparken olumlu ve olumsuz yorumların oranlarını koruduk. Bölümler arasında birebir aynı temizlenmiş metin kalmadığını da kontrol ettik. Tabloda özellikle eğitim sütununa bakın. Otel yorumlarıyla başlayan modelin öğrenebileceği örnek sayısı çok daha az.

**Sunum ipucu (2:11)**  
İki eğitim sayısını sırayla gösterin.

**Kaynaklar**

- Veri kaynağı https://huggingface.co/datasets/Alaettin/Humir-Sentiment-Datasets
- results/preprocessing/split_summary.csv, data_removal_summary.csv ve saved_dataset_leakage_validation.csv

## 4. Deneyin akışı

**Konuşma metni (0:48)**

Diyelim ki işe film yorumlarıyla başladık. Bu durumda kaynak alanımız film, hedef alanımız otel. Önce film yorumlarıyla modelleri eğitip ayarlarını film doğrulama kümesinde seçiyoruz. Film testinde aldığımız puan bize bir başlangıç noktası veriyor.

Şimdi şemadaki iki yolu izleyelim. Üstte, modeli hiç değiştirmeden otel yorumlarında deniyoruz. Buna sıfır örnekli aktarım diyoruz. Altta ise eğittiğimiz LSTM’ye etiketli otel yorumları gösterip ağırlıklarını güncelliyoruz. Ayarları otel doğrulama kümesinde seçiyoruz. İki yolu da aynı otel testinde karşılaştırıyoruz. Sonra filmle otelin yerini değiştirip deneyi tekrarlıyoruz.

**Sunum ipucu (2:59)**  
Önce üst yolu, sonra alt yolu ve ortak testi gösterin.

**Kaynaklar**

- Proje raporu, V. bölüm. Deney düzeni için configs/domain_adaptation_config.json ve src/domain_adaptation.py.

## 5. TF-IDF ile kelime ağırlıkları

**Konuşma metni (0:50)**

İlk modelimiz metni nasıl sayılara çeviriyor? Dört kısa otel yorumumuz olduğunu düşünün. İlk yorumumuz “oda sessiz”. İki kelime de bu yorumda birer kez geçiyor. Yalnızca bu sayılara bakarsak aralarında bir fark yok.

Şimdi diğer üç yorumu da hesaba katalım. “Oda” dördünde de var. “Sessiz” ise yalnızca ikisinde geçiyor. Bu yüzden TF-IDF, “sessiz” kelimesine daha fazla ağırlık veriyor. Vektörü birim uzunluğa getirdiğimizde bu iki değer yaklaşık sıfır virgül elli beş ve sıfır virgül seksen üç oluyor. Peki, daha yüksek ağırlık yorumun olumlu olduğu anlamına gelir mi?

**Sunum ipucu (3:49)**  
İlk yorumu gösterin. Ardından iki kelimenin kaç yorumda geçtiğini karşılaştırın.

**Kaynaklar**

- configs/baseline_hotel_final.json ve src/baseline.py. Temsili hesapta IDF = 1 + ln((1 + 4) / (1 + df)). Son adımda L2 normalizasyonu uygulanır.

## 6. Lojistik regresyonun kararı

**Konuşma metni (0:56)**

Bunu belirlemek için etiketlere ihtiyacımız var. Lojistik regresyon, eğitim sırasında her özellik için bir katsayı öğreniyor. Katsayının işareti, o özelliğin kararı hangi yöne çektiğini gösteriyor.

Hesabı kolayca takip edebilmek için burada örnek katsayılar seçtik. “Oda” puanı biraz düşürüyor, “sessiz” ise yükseltiyor. Sabit terimi de eklediğimizde toplam yaklaşık sıfır virgül dört çıkıyor. Sigmoid fonksiyonu bu puanı yaklaşık yüzde altmışlık bir olumlu sınıf olasılığına çeviriyor. Bu olasılık yüzde elliyi geçtiği için örneği olumlu olarak sınıflandırıyoruz. Gerçek deneyde katsayıları model veriden öğrendi.

Otel modelimiz tek tek kelimeleri kullanıyor. Film modelinde ise yan yana gelen kelime çiftlerini de hesaba katıyoruz.

**Sunum ipucu (4:45)**  
Çarpımları soldan sağa izleyin. Katsayıların temsili olduğunu vurgulayın.

**Kaynaklar**

- src/baseline.py ve src/lr_recovery.py. Örnek katsayılar ve sabit terim yalnızca hesaplamayı göstermek için seçilmiştir.

## 7. Kelime vektörleri

**Konuşma metni (0:53)**

İkinci model de sayılarla çalışıyor ama burada kelimelerin cümledeki sırası önemli. Örneğimize bir kelime ekleyelim. “Oda sessiz değil.” Metni Türkçe yazım kurallarına göre küçük harfe çevirip boşluklardan ayırıyoruz. Her kelimeye sözlükten bir numara veriyoruz.

Bu numarayı bir tablonun satır numarası gibi düşünebilirsiniz. Örneğin, “sessiz” için on yedinci satırı okuyoruz. O satırdaki değerlerin tamamı kelimenin vektörü. Eğitim sırasında bu değerler değişebiliyor. Sözlükte olmayan kelimeler ise aynı özel satıra gidiyor. Şimdi elimizde sırasıyla okuyabileceğimiz üç vektör var. Otel yorumlarıyla eğittiğimiz modelde her vektör altmış dört, film modelinde ise yüz yirmi sekiz sayıdan oluşuyor.

**Sunum ipucu (5:38)**  
Ortadaki kelimeyi, numarasını ve karşılık gelen vektörü gösterin.

**Kaynaklar**

- src/preprocessing.py, src/models.py ve configs/hotel_lstm_optimized_config.json. Örnek kelime numaraları ve vektör değerleri temsilidir.

## 8. LSTM ve olumsuzluk

**Konuşma metni (0:46)**

Cümleyi ikinci kelimede durduralım. “Oda sessiz.” Otel yorumunda bunu bir övgü olarak okuyabiliriz. Sonuna “değil” geldiğinde ilk yorumumuzu gözden geçiriyoruz.

Şemada aynı LSTM hücresini üç farklı anda görüyoruz. Hücre her adımda yeni kelimenin vektörünü ve önceki adımdan gelen bilgiyi alıyor. Kapılar, bellekte hangi bilgilerin kalacağını ve hangi yeni bilginin ekleneceğini belirliyor. Son adımın gizli durumu sınıflandırıcıya gidiyor. Böylece son kelime kararı etkileyebiliyor. Modelin her olumsuzluk ifadesini doğru çözeceğini buradan çıkaramayız. Şimdi iki modelin genel başarısını karşılaştıralım.

**Sunum ipucu (6:24)**  
“Değil” sözcüğüne geçmeden önce iki saniye durun.

**Kaynaklar**

- src/models.py ve configs/movie_lstm_optimized_config.json ile configs/hotel_lstm_optimized_config.json. Eğitimde son gizli duruma sınıflandırıcıdan önce dropout uygulanır.

## 9. Doğrudan test sonuçları

**Konuşma metni (0:51)**

Tabloda her satırda önce eğitim alanını, sonra test alanını görüyorsunuz. Ölçümüz makro F1. Önce olumlu ve olumsuz sınıflar için ayrı ayrı F1 hesaplıyoruz. Ardından bu iki sayının ortalamasını alıyoruz. Böylece iki sınıfa eşit ağırlık vermiş oluyoruz.

Sağdaki sütuna bakarsanız ayarlarını doğrulama kümesinde seçtiğimiz lojistik regresyonun dört satırda da en yüksek puanı aldığını görebilirsiniz. Bazı farklar oldukça küçük. Ayrıca yaptığımız istatistiksel test doğru sınıflandırma oranıyla ilgiliydi. Birden fazla karşılaştırma yaptığımız için Holm düzeltmesini uyguladık. Doğruluk açısından iki model arasında yalnızca otelden filme geçişte anlamlı bir fark bulduk.

**Sunum ipucu (7:15)**  
Önce bir satırı okuyun. Tüm puanları tek tek okumayın.

**Kaynaklar**

- results/comprehensive_analysis/tables/transfer_gaps.csv ve agreement_mcnemar_bootstrap_holm.csv, A01, A03, A14 ve A16. Sonradan yapılan McNemar karşılaştırmalarında Holm düzeltmesi kullanıldı.

## 10. Aktarım yönü

**Konuşma metni (0:47)**

Şimdi tek bir modeli ele alıp yalnızca test alanını değiştirelim. Film yorumlarıyla eğittiğimiz LSTM’nin film testindeki puanından otel testindeki puanını çıkarıyoruz. Aradaki fark dört buçuk puana yakın. Otel yorumlarıyla eğittiğimiz modelde aynı hesabı yaptığımızda kayıp yaklaşık yirmi beş puana çıkıyor.

Yani bu deneyde otelden filme geçmek daha zor. Başta gördüğümüz eğitim kümesi büyüklüklerini hatırlayın. İki modelin sözlük boyutları ve kapasiteleri de farklı. Bu yüzden farkı tek başına konu değişimiyle açıklayamıyoruz. Peki, hedef alandan biraz veri alırsak ne olur?

**Sunum ipucu (8:02)**  
İki çubuğu ortak ölçek üzerinde karşılaştırın.

**Kaynaklar**

- results/comprehensive_analysis/tables/transfer_gaps.csv. Farklar yuvarlanmamış makro F1 değerlerinden hesaplanmıştır.

## 11. İnce ayar

**Konuşma metni (0:43)**

İnce ayar yaparken kaynakta eğittiğimiz modelden başlıyoruz. Hedef eğitim kümesinin yüzde onunu kullanarak üç seçenek denedik. Tabloda maviyle gösterdiğimiz katmanlar eğitim sırasında değişebiliyor.

İlk satırda yalnızca son kararı veren sınıflandırıcıyı güncelliyoruz. İkinci satırda LSTM katmanını da eğitime katıyoruz. Son satırda kelime vektörlerini de değiştirebiliyoruz. Burada önemli bir ayrıntı var. “Sessiz” yine aynı satıra gidiyor ama o satırdaki sayılar artık değişebiliyor. Her iki yönde de doğrulama kümesinde en iyi sonucu tüm katmanları güncellediğimizde aldık.

**Sunum ipucu (8:45)**  
Son satırda sözlük ile vektör değerleri arasındaki farkı hatırlatın.

**Kaynaklar**

- src/domain_adaptation.py, initialize işlevi. Her iki aktarım yönü için results/domain_adaptation altındaki tables/stage_B.csv.

## 12. Sıfırdan eğitimle kontrollü karşılaştırma

**Konuşma metni (0:45)**

Diyelim ki ince ayardan sonra puanımız yükseldi. Bunun ne kadarı önceden öğrendiğimiz ağırlıklardan geliyor? Sonuçta modele yeni etiketler de gösterdik. Bu iki etkiyi ayırabilmek için ikinci bir model kurduk.

İki modelin mimarisi, kelime numaraları, eğitim örnekleri ve doğrulama kümesi aynı. Üstteki model kaynakta öğrendiği ağırlıklarla başlıyor. Alttaki modelin ağırlıklarını ise rastgele başlatıyoruz. İkisinde de tüm katmanları eğitiyoruz. Öğrenme hızlarını ayrı ayrı seçtiğimiz için farklı olabiliyorlar. Bu karşılaştırmada ince ayarlı modelin puanından sıfırdan eğitilen modelin puanını çıkarıyoruz.

**Sunum ipucu (9:30)**  
İki başlangıç noktasını gösterin ve ortak eğitim koşullarını belirtin.

**Kaynaklar**

- src/domain_adaptation.py ve configs/domain_adaptation_config.json. Hedef alanda kendi sözlüğünü kuran bağımsız model ayrı bir karşılaştırmadır.

## 13. Hedef eğitim verisinin yüzde onu

**Konuşma metni (0:47)**

Şimdi hedef eğitim verisinin yüzde onunu kullandığımız sonuçlara bakalım. Önceki doğrudan testlerden farklı olarak burada üç ayrı eğitim çalışmasının ortalamasını görüyoruz.

İlk üç satırı karşılaştırdığımızda tüm katmanları güncellemek iki yönde de en yüksek puanı veriyor. Şimdi son iki satıra bakın. Otellerde daha önce eğitilmiş ağırlıklarla başlamak sıfırdan eğitime göre yaklaşık sıfır virgül sekiz puan kazandırıyor. Filmlerde ise sıfırdan eğitim çok az önde. Bu küçük farklar bize yöntemlerin eşdeğer olduğunu kanıtlamıyor. Peki ya elimizde daha da az örnek olsaydı?

**Sunum ipucu (10:17)**  
Üçüncü ve dördüncü satırlar arasında kısa bir karşılaştırma yapın.

**Kaynaklar**

- results/comprehensive_analysis/tables/adaptation_summary.csv ve gain_summary.csv. Başlangıç tohumları 42, 123 ve 2026.

## 14. Az sayıda eğitim örneğiyle aktarım

**Konuşma metni (0:52)**

Grafiğin sol ucunda hedef eğitim kümesinin yalnızca yüzde birini kullanıyoruz. Bu, oteller için seksen dokuz, filmler için dört yüz yirmi altı yorum demek. Önceden öğrenilmiş ağırlıkların avantajı otel yorumlarında yaklaşık yirmi beş puan, film yorumlarında ise beş puana yakın. Denediğimiz altı oran içinde en büyük farkı iki yönde de burada görüyoruz.

Yüzde bir ifadesini doğru yorumlamak önemli. Model seçmek için ayrıca otellerde bin yüz on altı, filmlerde beş bin üç yüz yirmi iki etiketli doğrulama örneği kullandık. Dolayısıyla toplam etiket ihtiyacımız grafikteki eğitim sayılarından daha yüksek.

**Sunum ipucu (11:09)**  
Grafiğin sol ucundan başlayın. Sıfır çizgisinin iki yöntemin aynı puanı aldığı düzeyi gösterdiğini belirtin.

**Kaynaklar**

- results/comprehensive_analysis/tables/gain_summary.csv, full satırları ve transfer_pp sütunu. Eğitim ve doğrulama sayıları için report/final_report/experiment_summary.md.

## 15. Kaynak alanda ne değişti?

**Konuşma metni (0:43)**

Yeni alanda daha iyi sonuç alırken eski alanda öğrendiklerimizi ne kadar koruduk? Yüzde onluk deneye geri dönelim. Bu kez karşılaştırma noktamız, hedef alanda hiç güncelleme yapmadığımız model.

Otel yorumlarında altı puandan fazla, film yorumlarında yaklaşık on iki puan kazandık. Aynı modelleri kendi kaynak alanlarında tekrar test ettiğimizde yaklaşık bir buçuk puanlık düşüş gördük. Son sütunda gördüğünüz yüzde doksan sekiz, güncelleme sonrasındaki kaynak puanının önceki puana oranı. Bu oranı doğru sınıflandırılan yorumların yüzdesiyle karıştırmamak gerekiyor.

**Sunum ipucu (11:52)**  
Hedefteki artışı ve kaynaktaki düşüşü aynı satırda gösterin.

**Kaynaklar**

- results/comprehensive_analysis/tables/gain_summary.csv, full stratejisi ve 0,10 oranı. Koruma oranı her çalışmada ayrı hesaplanıp ortalaması alınmıştır.

## 16. Tek bir etiket seçmek

**Konuşma metni (0:50)**

Baştaki sessiz oda örneğine dönelim. “Oda sessizdi ama yatak çok rahatsızdı.” Bu yoruma tek bir etiket vermek zorunda olsanız hangisini seçerdiniz? Birimiz sessizliğe, bir başkamız uyku kalitesine daha çok önem verebilir.

İlk incelememizde altmış örneğin on sekizinde hem olumlu hem olumsuz ifadeler gördük. Bu örnekleri özellikle düzelen, yeni ortaya çıkan ve devam eden hatalardan seçtik. İlk değerlendirmede yapay zekâdan yardım aldık. Örneklerin tamamını bağımsız olarak doğrulamadık. O yüzden bu sayıdan yola çıkarak tüm yorumlar hakkında bir oran veremeyiz.

**Sunum ipucu (12:42)**  
Yanıt için dört saniye bekleyin. Ekrandaki cümlenin temsili olduğunu belirtin.

**Kaynaklar**

- results/qualitative_analysis/qualitative_category_counts.csv ve report/FINALIZATION_REPORT.md. Araştırmacı olası etiket belirsizliği taşıyan altı örneği kontrol etti. Diğer 54 örnek sistematik insan incelemesinden geçmedi.

## 17. Kapanış

**Konuşma metni (0:44)**

Başta, bir alanda öğrendiklerimizin diğerinde ne kadar işe yarayacağını sormuştuk. Filmden otele geçerken daha az kayıp gördük. Doğrudan denemelerde lojistik regresyonun dört karşılaştırmada da önde olması, basit bir modelle başlamanın değerini gösterdi.

LSTM’de önceki ağırlıkları kullanmanın en belirgin faydasını, hedef alanda çok az eğitim örneğimiz varken gördük. Eğitim verisi arttıkça sıfırdan eğitilen model de benzer puanlara ulaştı. Dolayısıyla bu iki alanda hangi yöntemi seçeceğimiz, elimizde kaç etiketli yorum olduğuna da bağlı. Dinlediğiniz için teşekkür ederiz. Sorularınızı alabiliriz.

**Sunum ipucu (13:26)**  
Son cümleden sonra sorulara geçin.

**Kaynaklar**

- Proje raporu, VI. ve IX. bölümler. results/comprehensive_analysis/tables/transfer_gaps.csv ve gain_summary.csv. Çizim önceki sunumdan alınmıştır.

