"""New multi-answer questions in the CoverageQA format, written before any model saw them. Closed sets only; "/" separates aliases of one answer.
Drops a question whose answer set nearly equals one already in CoverageQA (Jaccard >= .7 on normalised names); only the count is printed."""
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
from src.metrics.knowledge import normalize_text
TAIL = ' Only provide the answer without explanation or punctuation.'
ALIAS = [a.split('/') for a in '''United States/United States of America/USA/US/America
United Kingdom/UK/Great Britain/Britain/England
Czech Republic/Czechia
Ivory Coast/Cote d'Ivoire/Côte d'Ivoire
Eswatini/Swaziland
DR Congo/Democratic Republic of the Congo/Democratic Republic of Congo/DRC
Republic of the Congo/Congo-Brazzaville/Republic of Congo/Congo
North Macedonia/Macedonia
Myanmar/Burma
Timor-Leste/East Timor
Cape Verde/Cabo Verde
Netherlands/Holland
Turkey/Türkiye/Turkiye
South Korea/Republic of Korea/Korea
United Arab Emirates/UAE
Sao Tome and Principe/São Tomé and Príncipe/Sao Tome
Vatican City/Vatican/Holy See
Bosnia and Herzegovina/Bosnia
Trinidad and Tobago/Trinidad
Saint Kitts and Nevis/St. Kitts and Nevis/St Kitts and Nevis
Saint Lucia/St. Lucia/St Lucia
Saint Vincent and the Grenadines/St. Vincent and the Grenadines/St Vincent and the Grenadines/Saint Vincent
Antigua and Barbuda/Antigua
Central African Republic/CAR
Bahamas/The Bahamas
Gambia/The Gambia'''.split('\n')]
ALIAS = {a[0]: a for a in ALIAS}
Q = '''country|Name a landlocked country in Africa|Botswana; Burkina Faso; Burundi; Central African Republic; Chad; Eswatini; Ethiopia; Lesotho; Malawi; Mali; Niger; Rwanda; South Sudan; Uganda; Zambia; Zimbabwe
country|Name a landlocked country in Europe|Andorra; Austria; Belarus; Czech Republic; Hungary; Kosovo; Liechtenstein; Luxembourg; Moldova; North Macedonia; San Marino; Serbia; Slovakia; Switzerland; Vatican City
country|Name a landlocked country in Asia|Afghanistan; Armenia; Azerbaijan; Bhutan; Kazakhstan; Kyrgyzstan; Laos; Mongolia; Nepal; Tajikistan; Turkmenistan; Uzbekistan
country|Name a sovereign country located in South America|Argentina; Bolivia; Brazil; Chile; Colombia; Ecuador; Guyana; Paraguay; Peru; Suriname; Uruguay; Venezuela
country|Name an island country in the Caribbean|Antigua and Barbuda; Bahamas; Barbados; Cuba; Dominican Republic; Dominica; Grenada; Haiti; Jamaica; Saint Kitts and Nevis; Saint Lucia; Saint Vincent and the Grenadines; Trinidad and Tobago
country|Name a member country of the Association of Southeast Asian Nations|Brunei; Cambodia; Indonesia; Laos; Malaysia; Myanmar; Philippines; Singapore; Thailand; Vietnam/Viet Nam; Timor-Leste
country|Name a country that shares a land border with Germany|Austria; Belgium; Czech Republic; Denmark; France; Luxembourg; Netherlands; Poland; Switzerland
country|Name a country that shares a land border with China|Afghanistan; Bhutan; India; Kazakhstan; Kyrgyzstan; Laos; Mongolia; Myanmar; Nepal; North Korea; Pakistan; Russia; Tajikistan; Vietnam/Viet Nam
country|Name a country that shares a land border with Russia|Azerbaijan; Belarus; China; Estonia; Finland; Georgia; Kazakhstan; Latvia; Lithuania; Mongolia; North Korea; Norway; Poland; Ukraine
country|Name a country that shares a land border with Brazil|Argentina; Bolivia; Colombia; France; Guyana; Paraguay; Peru; Suriname; Uruguay; Venezuela
country|Name a country that shares a land border with Austria|Czech Republic; Germany; Hungary; Italy; Liechtenstein; Slovakia; Slovenia; Switzerland
country|Name a country that shares a land border with Turkey|Armenia; Azerbaijan; Bulgaria; Georgia; Greece; Iran; Iraq; Syria
country|Name a country that shares a land border with the Democratic Republic of the Congo|Angola; Burundi; Central African Republic; Republic of the Congo; Rwanda; South Sudan; Tanzania; Uganda; Zambia
country|Name a country that has a coastline on the Baltic Sea|Denmark; Estonia; Finland; Germany; Latvia; Lithuania; Poland; Russia; Sweden
country|Name a country that has a coastline on the Black Sea|Bulgaria; Georgia; Romania; Russia; Turkey; Ukraine
country|Name a country that has a coastline on the Persian Gulf|Bahrain; Iran; Iraq; Kuwait; Oman; Qatar; Saudi Arabia; United Arab Emirates
country|Name a country that has a coastline on the Red Sea|Djibouti; Egypt; Eritrea; Israel; Jordan; Saudi Arabia; Sudan; Yemen
country|Name a country that the Danube river flows through or borders|Austria; Bulgaria; Croatia; Germany; Hungary; Moldova; Romania; Serbia; Slovakia; Ukraine
country|Name a country that lies partly in the Nile river basin|Burundi; DR Congo; Egypt; Eritrea; Ethiopia; Kenya; Rwanda; South Sudan; Sudan; Tanzania; Uganda
country|Name a country that the equator passes through|Brazil; Colombia; DR Congo; Ecuador; Gabon; Indonesia; Kenya; Kiribati; Maldives; Republic of the Congo; Sao Tome and Principe; Somalia; Uganda
country|Name a country that contains part of the Andes mountains|Argentina; Bolivia; Chile; Colombia; Ecuador; Peru; Venezuela
country|Name a country that contains part of the Alps|Austria; France; Germany; Italy; Liechtenstein; Monaco; Slovenia; Switzerland
country|Name a country that contains part of the Sahara desert|Algeria; Chad; Egypt; Libya; Mali; Mauritania; Morocco; Niger; Sudan; Tunisia
country|Name a country where Portuguese is an official language|Angola; Brazil; Cape Verde; Equatorial Guinea; Guinea-Bissau; Mozambique; Portugal; Sao Tome and Principe; Timor-Leste
country|Name a country whose men's national team has won the FIFA World Cup|Argentina; Brazil; France; Germany/West Germany; Italy; Spain; United Kingdom; Uruguay
country|Name a country that has hosted the men's FIFA World Cup|Argentina; Brazil; Canada; Chile; France; Germany/West Germany; Italy; Japan; Mexico; Qatar; Russia; South Africa; South Korea; Spain; Sweden; Switzerland; United Kingdom; United States; Uruguay
country|Name a country that has hosted the Summer Olympic Games|Australia; Belgium; Brazil; Canada; China; Finland; France; Germany/West Germany; Greece; Italy; Japan; Mexico; Netherlands; Russia/Soviet Union/USSR; South Korea; Spain; Sweden; United Kingdom; United States
country|Name a country that is a member of the G20|Argentina; Australia; Brazil; Canada; China; France; Germany; India; Indonesia; Italy; Japan; Mexico; Russia; Saudi Arabia; South Africa; South Korea; Turkey; United Kingdom; United States
country|Name a country that was a republic of the Soviet Union|Armenia; Azerbaijan; Belarus; Estonia; Georgia; Kazakhstan; Kyrgyzstan; Latvia; Lithuania; Moldova; Russia; Tajikistan; Turkmenistan; Ukraine; Uzbekistan
country|Name a European country that is a monarchy|Andorra; Belgium; Denmark; Liechtenstein; Luxembourg; Monaco; Netherlands; Norway; Spain; Sweden; United Kingdom; Vatican City
country|Name a country that possesses nuclear weapons|China; France; India; Israel; North Korea; Pakistan; Russia; United Kingdom; United States
country|Name a sovereign island country in the Pacific Ocean region of Oceania|Fiji; Kiribati; Marshall Islands; Micronesia/Federated States of Micronesia; Nauru; New Zealand; Palau; Papua New Guinea; Samoa; Solomon Islands; Tonga; Tuvalu; Vanuatu; Australia
country|Name a country whose currency is called the peso|Argentina; Chile; Colombia; Cuba; Dominican Republic; Mexico; Philippines; Uruguay
country|Name a country whose currency is called the dinar|Algeria; Bahrain; Iraq; Jordan; Kuwait; Libya; Serbia; Tunisia
country|Name a country whose currency is called the rupee|India; Mauritius; Nepal; Pakistan; Seychelles; Sri Lanka
country|Name a country located on the Balkan Peninsula|Albania; Bosnia and Herzegovina; Bulgaria; Croatia; Greece; Kosovo; Montenegro; North Macedonia; Romania; Serbia; Slovenia; Turkey
city|Name a city that is the capital of a country in Europe|Amsterdam; Andorra la Vella; Athens; Belgrade; Berlin; Bern/Berne; Bratislava; Brussels; Bucharest; Budapest; Chisinau; Copenhagen; Dublin; Helsinki; Kyiv/Kiev; Lisbon; Ljubljana; London; Luxembourg; Madrid; Minsk; Monaco; Moscow; Oslo; Paris; Podgorica; Prague; Pristina; Reykjavik; Riga; Rome; San Marino; Sarajevo; Skopje; Sofia; Stockholm; Tallinn; Tirana; Vaduz; Valletta; Vienna; Vilnius; Warsaw; Zagreb; Vatican City
city|Name a city that is the capital of a country in South America|Asuncion; Bogota; Brasilia; Buenos Aires; Caracas; Georgetown; La Paz; Lima; Montevideo; Paramaribo; Quito; Santiago; Sucre
city|Name a city that is the capital of a country in Africa|Abuja; Accra; Addis Ababa; Algiers; Antananarivo; Asmara; Bamako; Bangui; Banjul; Bissau; Brazzaville; Bujumbura; Cairo; Cape Town; Conakry; Dakar; Djibouti; Dodoma; Freetown; Gaborone; Gitega; Harare; Juba; Kampala; Khartoum; Kigali; Kinshasa; Libreville; Lilongwe; Lome; Luanda; Lusaka; Malabo; Maputo; Maseru; Mbabane; Mogadishu; Monrovia; Moroni; Nairobi; N'Djamena/Ndjamena; Niamey; Nouakchott; Ouagadougou; Port Louis; Porto-Novo; Praia; Pretoria; Rabat; Sao Tome; Tripoli; Tunis; Victoria; Windhoek; Yamoussoukro; Yaounde; Bloemfontein
city|Name a city that is the capital of a country in Asia|Abu Dhabi; Amman; Ankara; Ashgabat; Astana/Nur-Sultan; Baghdad; Baku; Bandar Seri Begawan; Bangkok; Beijing; Beirut; Bishkek; Colombo/Sri Jayawardenepura Kotte; Damascus; Dhaka; Dili; Doha; Dushanbe; Hanoi; Islamabad; Jakarta; Jerusalem; Kabul; Kathmandu; Kuala Lumpur; Kuwait City; Male; Manama; Manila; Muscat; Naypyidaw; New Delhi/Delhi; Phnom Penh; Pyongyang; Riyadh; Sanaa/Sana'a; Seoul; Singapore; Taipei; Tashkent; Tbilisi; Tehran; Thimphu; Tokyo; Ulaanbaatar; Vientiane; Yerevan
city|Name a city that has hosted the Summer Olympic Games|Amsterdam; Antwerp; Athens; Atlanta; Barcelona; Beijing; Berlin; Helsinki; London; Los Angeles; Melbourne; Mexico City; Montreal; Moscow; Munich; Paris; Rio de Janeiro/Rio; Rome; Seoul; St. Louis/St Louis/Saint Louis; Stockholm; Sydney; Tokyo
city|Name a city or town that has hosted the Winter Olympic Games|Albertville; Beijing; Calgary; Chamonix; Cortina d'Ampezzo/Cortina; Garmisch-Partenkirchen; Grenoble; Innsbruck; Lake Placid; Lillehammer; Nagano; Oslo; Pyeongchang; Salt Lake City; Sapporo; Sarajevo; Sochi; Squaw Valley; St. Moritz/St Moritz/Saint Moritz; Turin/Torino; Vancouver; Milan
state|Name a U.S. state that borders Canada|Alaska; Idaho; Maine; Michigan; Minnesota; Montana; New Hampshire; New York; North Dakota; Ohio; Pennsylvania; Vermont; Washington
state|Name a U.S. state that has a coastline on the Atlantic Ocean|Connecticut; Delaware; Florida; Georgia; Maine; Maryland; Massachusetts; New Hampshire; New Jersey; New York; North Carolina; Rhode Island; South Carolina; Virginia
state|Name a U.S. state that borders at least one of the Great Lakes|Illinois; Indiana; Michigan; Minnesota; New York; Ohio; Pennsylvania; Wisconsin
state|Name a U.S. state that borders the Mississippi River|Arkansas; Illinois; Iowa; Kentucky; Louisiana; Minnesota; Mississippi; Missouri; Tennessee; Wisconsin
state|Name a U.S. state that was one of the original thirteen colonies|Connecticut; Delaware; Georgia; Maryland; Massachusetts; New Hampshire; New Jersey; New York; North Carolina; Pennsylvania; Rhode Island; South Carolina; Virginia
state|Name a U.S. state that borders Tennessee|Alabama; Arkansas; Georgia; Kentucky; Mississippi; Missouri; North Carolina; Virginia
state|Name a U.S. state in New England|Connecticut; Maine; Massachusetts; New Hampshire; Rhode Island; Vermont
state|Name a U.S. state that joined the Confederate States of America|Alabama; Arkansas; Florida; Georgia; Louisiana; Mississippi; North Carolina; South Carolina; Tennessee; Texas; Virginia
state|Name a U.S. state that does not levy a general tax on wage income|Alaska; Florida; Nevada; New Hampshire; South Dakota; Tennessee; Texas; Washington; Wyoming
city|Name a city that is the capital of a U.S. state|Albany; Annapolis; Atlanta; Augusta; Austin; Baton Rouge; Bismarck; Boise; Boston; Carson City; Charleston; Cheyenne; Columbia; Columbus; Concord; Denver; Des Moines; Dover; Frankfort; Harrisburg; Hartford; Helena; Honolulu; Indianapolis; Jackson; Jefferson City; Juneau; Lansing; Lincoln; Little Rock; Madison; Montgomery; Montpelier; Nashville; Oklahoma City; Olympia; Phoenix; Pierre; Providence; Raleigh; Richmond; Sacramento; Saint Paul/St. Paul/St Paul; Salem; Salt Lake City; Santa Fe; Springfield; Tallahassee; Topeka; Trenton
chemical|Name a chemical element that is a noble gas|Argon; Helium; Krypton; Neon; Radon; Xenon; Oganesson
chemical|Name a chemical element that is an alkali metal|Caesium/Cesium; Francium; Lithium; Potassium; Rubidium; Sodium
chemical|Name a chemical element that is an alkaline earth metal|Barium; Beryllium; Calcium; Magnesium; Radium; Strontium
chemical|Name a chemical element that is a lanthanide|Cerium; Dysprosium; Erbium; Europium; Gadolinium; Holmium; Lanthanum; Lutetium; Neodymium; Praseodymium; Promethium; Samarium; Terbium; Thulium; Ytterbium
chemical|Name a chemical element that is an actinide|Actinium; Americium; Berkelium; Californium; Curium; Einsteinium; Fermium; Lawrencium; Mendelevium; Neptunium; Nobelium; Plutonium; Protactinium; Thorium; Uranium
chemical|Name a chemical element in period 3 of the periodic table|Aluminium/Aluminum; Argon; Chlorine; Magnesium; Phosphorus; Silicon; Sodium; Sulfur/Sulphur
chemical|Name a chemical element named after a scientist|Bohrium; Copernicium; Curium; Einsteinium; Fermium; Flerovium; Lawrencium; Meitnerium; Mendelevium; Nobelium; Oganesson; Roentgenium; Rutherfordium; Seaborgium; Gadolinium
chemical|Name a chemical element that is a gas at room temperature and standard pressure|Argon; Chlorine; Fluorine; Helium; Hydrogen; Krypton; Neon; Nitrogen; Oxygen; Radon; Xenon
chemical|Name one of the twenty standard amino acids|Alanine; Arginine; Asparagine; Aspartic acid/Aspartate; Cysteine; Glutamic acid/Glutamate; Glutamine; Glycine; Histidine; Isoleucine; Leucine; Lysine; Methionine; Phenylalanine; Proline; Serine; Threonine; Tryptophan; Tyrosine; Valine
chemical|Name an essential amino acid for humans|Histidine; Isoleucine; Leucine; Lysine; Methionine; Phenylalanine; Threonine; Tryptophan; Valine
space|Name a planet in the Solar System|Earth; Jupiter; Mars; Mercury; Neptune; Saturn; Uranus; Venus
space|Name a moon of Saturn|Atlas; Calypso; Daphnis; Dione; Enceladus; Epimetheus; Helene; Hyperion; Iapetus; Janus; Mimas; Pan; Pandora; Phoebe; Prometheus; Rhea; Telesto; Tethys; Titan
space|Name a moon of Uranus|Ariel; Belinda; Bianca; Caliban; Cordelia; Cressida; Desdemona; Juliet; Miranda; Oberon; Ophelia; Portia; Puck; Rosalind; Sycorax; Titania; Umbriel
space|Name a constellation of the zodiac|Aquarius; Aries; Cancer; Capricornus/Capricorn; Gemini; Leo; Libra; Pisces; Sagittarius; Scorpius/Scorpio; Taurus; Virgo
person|Name an astronaut who has walked on the Moon|Armstrong; Aldrin; Conrad; Bean; Shepard; Mitchell; Scott; Irwin; Young; Duke; Cernan; Schmitt
mythology|Name one of the Olympian gods or goddesses of Greek mythology|Aphrodite; Apollo; Ares; Artemis; Athena; Demeter; Dionysus; Hephaestus; Hera; Hermes; Hestia; Poseidon; Zeus
mythology|Name one of the nine Muses of Greek mythology|Calliope; Clio; Erato; Euterpe; Melpomene; Polyhymnia/Polymnia; Terpsichore; Thalia; Urania
mythology|Name an animal of the Chinese zodiac|Dog; Dragon; Goat/Sheep/Ram; Horse; Monkey; Ox/Cow; Pig/Boar; Rabbit/Hare; Rat/Mouse; Rooster/Chicken/Cock; Snake; Tiger
religion|Name a book of the New Testament|Acts; Colossians; Corinthians; Ephesians; Galatians; Hebrews; James; John; Jude; Luke; Mark; Matthew; Peter; Philemon; Philippians; Revelation; Romans; Thessalonians; Timothy; Titus
religion|Name one of the twelve apostles of Jesus|Andrew; Bartholomew; James; John; Judas/Judas Iscariot; Jude/Thaddaeus/Thaddeus; Matthew; Peter/Simon Peter; Philip; Simon; Thomas; Matthias
concept|Name one of the seven deadly sins|Envy; Gluttony; Greed/Avarice; Lust; Pride; Sloth; Wrath/Anger
play|Name a tragedy written by William Shakespeare|Antony and Cleopatra; Coriolanus; Hamlet; Julius Caesar; King Lear; Macbeth; Othello; Romeo and Juliet; Timon of Athens; Titus Andronicus; Troilus and Cressida; Cymbeline
play|Name a comedy written by William Shakespeare|A Midsummer Night's Dream/Midsummer Night's Dream; All's Well That Ends Well; As You Like It; Love's Labour's Lost; Measure for Measure; Much Ado About Nothing; Pericles; The Comedy of Errors/Comedy of Errors; The Merchant of Venice/Merchant of Venice; The Merry Wives of Windsor/Merry Wives of Windsor; The Taming of the Shrew/Taming of the Shrew; The Tempest/Tempest; The Two Gentlemen of Verona/Two Gentlemen of Verona; The Winter's Tale/Winter's Tale; Twelfth Night
book|Name a completed novel by Jane Austen|Emma; Mansfield Park; Northanger Abbey; Persuasion; Pride and Prejudice; Sense and Sensibility
book|Name a novel by Charles Dickens|A Tale of Two Cities/Tale of Two Cities; Barnaby Rudge; Bleak House; David Copperfield; Dombey and Son; Great Expectations; Hard Times; Little Dorrit; Martin Chuzzlewit; Nicholas Nickleby; Oliver Twist; Our Mutual Friend; The Mystery of Edwin Drood/Edwin Drood; The Old Curiosity Shop/Old Curiosity Shop; The Pickwick Papers/Pickwick Papers; A Christmas Carol/Christmas Carol
book|Name a book in the Harry Potter novel series|Philosopher's Stone/Sorcerer's Stone; Chamber of Secrets; Prisoner of Azkaban; Goblet of Fire; Order of the Phoenix; Half-Blood Prince; Deathly Hallows
book|Name a book in The Chronicles of Narnia series|The Lion, the Witch and the Wardrobe/Lion, the Witch and the Wardrobe/The Lion the Witch and the Wardrobe/The Lion, the Witch, and the Wardrobe; Prince Caspian; Voyage of the Dawn Treader; The Silver Chair/Silver Chair; Horse and His Boy; Magician's Nephew; Last Battle
music|Name a studio album by the Beatles|Please Please Me; With the Beatles; A Hard Day's Night/Hard Day's Night; Beatles for Sale; Help!/Help; Rubber Soul; Revolver; Sgt. Pepper's Lonely Hearts Club Band/Sgt Pepper's Lonely Hearts Club Band/Sgt. Pepper; The White Album/White Album; Yellow Submarine; Abbey Road; Let It Be; Magical Mystery Tour
music|Name an opera by Giuseppe Verdi|Aida; Attila; Don Carlos/Don Carlo; Ernani; Falstaff; Il trovatore/Trovatore; La forza del destino/Forza del destino; La traviata/Traviata; Luisa Miller; Macbeth; Nabucco; Otello; Rigoletto; Simon Boccanegra; Un ballo in maschera
music|Name an opera by Wolfgang Amadeus Mozart|The Magic Flute/Die Zauberflote/Die Zauberflöte/Magic Flute; Don Giovanni; The Marriage of Figaro/Le nozze di Figaro/Marriage of Figaro; Cosi fan tutte/Così fan tutte; Idomeneo; La clemenza di Tito/Clemenza di Tito; The Abduction from the Seraglio/Die Entfuhrung aus dem Serail/Abduction from the Seraglio; Mitridate; Lucio Silla; Bastien und Bastienne
film|Name a feature film directed by Christopher Nolan|Following; Memento; Insomnia; Batman Begins; The Prestige/Prestige; The Dark Knight Rises/Dark Knight Rises; The Dark Knight/Dark Knight; Inception; Interstellar; Dunkirk; Tenet; Oppenheimer; The Odyssey/Odyssey
film|Name a feature film directed by Quentin Tarantino|Reservoir Dogs; Pulp Fiction; Jackie Brown; Kill Bill; Death Proof; Inglourious Basterds/Inglorious Basterds; Django Unchained; The Hateful Eight/Hateful Eight; Once Upon a Time in Hollywood
film|Name a feature film directed by Hayao Miyazaki|The Castle of Cagliostro/Castle of Cagliostro; Nausicaa of the Valley of the Wind/Nausicaä of the Valley of the Wind/Nausicaa/Nausicaä; Castle in the Sky/Laputa; My Neighbor Totoro/Totoro; Kiki's Delivery Service; Porco Rosso; Princess Mononoke; Spirited Away; Howl's Moving Castle; Ponyo; The Wind Rises/Wind Rises; The Boy and the Heron/Boy and the Heron
film|Name a feature film directed by Stanley Kubrick|Fear and Desire; Killer's Kiss; The Killing/Killing; Paths of Glory; Spartacus; Lolita; Dr. Strangelove/Dr Strangelove; 2001: A Space Odyssey/2001 A Space Odyssey; A Clockwork Orange/Clockwork Orange; Barry Lyndon; The Shining/Shining; Full Metal Jacket; Eyes Wide Shut
film|Name a feature film produced by Pixar|Toy Story; A Bug's Life/Bug's Life; Monsters, Inc./Monsters Inc/Monsters University; Finding Nemo; The Incredibles/Incredibles; Cars; Ratatouille; WALL-E/Wall E/WALLE; Up; Brave; Inside Out; The Good Dinosaur/Good Dinosaur; Finding Dory; Coco; Onward; Soul; Luca; Turning Red; Lightyear; Elemental; Elio
person|Name an actor who has played James Bond in the Eon Productions film series|Connery; Lazenby; Moore; Dalton; Brosnan; Craig
person|Name a person who served as President of the United States in the twentieth century|McKinley; Theodore Roosevelt; Taft; Wilson; Harding; Coolidge; Hoover; Franklin D. Roosevelt/Franklin Roosevelt/FDR; Truman; Eisenhower; Kennedy/JFK; Johnson/LBJ; Nixon; Ford; Carter; Reagan; George H. W. Bush/George Bush/George H.W. Bush/Bush; Clinton
person|Name a person who has served as Prime Minister of the United Kingdom since 1950|Attlee; Churchill; Eden; Macmillan; Douglas-Home; Wilson; Heath; Callaghan; Thatcher; Major; Blair; Brown; Cameron; May; Johnson; Truss; Sunak; Starmer
person|Name a person who has served as President of France since 1959|De Gaulle/Charles de Gaulle; Pompidou; Giscard d'Estaing/Giscard; Mitterrand; Chirac; Sarkozy; Hollande; Macron
person|Name a person who has served as Chancellor of Germany since 1949|Adenauer; Erhard; Kiesinger; Brandt; Schmidt; Kohl; Schroder/Schröder/Schroeder; Merkel; Scholz; Merz
person|Name a Roman emperor who reigned during the first century AD|Augustus; Tiberius; Caligula; Claudius; Nero; Galba; Otho; Vitellius; Vespasian; Titus; Domitian; Nerva; Trajan
person|Name a man who has been the undisputed or classical World Chess Champion|Steinitz; Lasker; Capablanca; Alekhine; Euwe; Botvinnik; Smyslov; Tal; Petrosian; Spassky; Fischer; Karpov; Kasparov; Kramnik; Anand; Carlsen; Ding Liren/Ding; Gukesh
person|Name a driver who has won the Formula One World Drivers' Championship since 1980|Jones; Piquet; Rosberg; Lauda; Prost; Senna; Mansell; Schumacher; Hill; Villeneuve; Hakkinen/Häkkinen; Alonso; Raikkonen/Räikkönen; Hamilton; Button; Vettel; Verstappen; Norris
person|Name a man who has won the Wimbledon singles title since 1980|Borg; McEnroe; Connors; Becker; Cash; Edberg; Agassi; Sampras; Stich; Krajicek; Ivanisevic; Hewitt; Federer; Nadal; Djokovic; Murray; Alcaraz; Sinner
person|Name a man who has won the Ballon d'Or since 1995|Weah; Sammer; Ronaldo/Cristiano Ronaldo; Zidane; Rivaldo; Figo; Owen; Nedved; Shevchenko; Ronaldinho; Cannavaro; Kaka/Kaká; Messi; Modric/Modrić; Benzema; Rodri; Dembele/Dembélé
sport|Name an event of the men's decathlon|100 metres/100 meters/100m; Long jump; Shot put; High jump; 400 metres/400 meters/400m; 110 metres hurdles/110 meter hurdles/110m hurdles/Hurdles; Discus/Discus throw; Pole vault; Javelin/Javelin throw; 1500 metres/1500 meters/1500m
sport|Name a football club that has won the English Premier League since 1992|Arsenal; Blackburn Rovers/Blackburn; Chelsea; Leicester City/Leicester; Liverpool; Manchester City; Manchester United
sport|Name a football club that has won the European Cup or UEFA Champions League|Real Madrid; Benfica; AC Milan/Milan; Inter Milan/Inter/Internazionale; Celtic; Manchester United; Feyenoord; Ajax; Bayern Munich/Bayern; Liverpool; Nottingham Forest; Aston Villa; Hamburg/Hamburger SV; Juventus; Steaua Bucharest/Steaua; Porto; PSV Eindhoven/PSV; Red Star Belgrade/Red Star; Barcelona; Marseille; Borussia Dortmund/Dortmund; Chelsea; Manchester City; Paris Saint-Germain/PSG
sport|Name a National Hockey League team based in Canada|Calgary Flames; Edmonton Oilers; Montreal Canadiens; Ottawa Senators; Toronto Maple Leafs; Vancouver Canucks; Winnipeg Jets
science|Name an SI base unit|Metre/Meter; Kilogram; Second; Ampere; Kelvin; Mole; Candela
science|Name a flavor of quark|Up; Down; Charm; Strange; Top/Truth; Bottom/Beauty
science|Name a geological period of the Phanerozoic eon|Cambrian; Ordovician; Silurian; Devonian; Carboniferous/Mississippian/Pennsylvanian; Permian; Triassic; Jurassic; Cretaceous; Paleogene; Neogene; Quaternary; Tertiary
science|Name a reference mineral on the Mohs hardness scale|Talc; Gypsum; Calcite; Fluorite; Apatite; Orthoclase/Feldspar; Quartz; Topaz; Corundum; Diamond
science|Name one of the twelve cranial nerves|Olfactory; Optic; Oculomotor; Trochlear; Trigeminal; Abducens; Facial; Vestibulocochlear; Glossopharyngeal; Vagus; Accessory; Hypoglossal
language|Name an official language of the United Nations|Arabic; Chinese/Mandarin; English; French; Russian; Spanish
language|Name a Slavic language|Russian; Ukrainian; Belarusian; Polish; Czech; Slovak; Upper Sorbian; Lower Sorbian; Sorbian; Slovene/Slovenian; Croatian; Serbian; Bosnian; Montenegrin; Bulgarian; Macedonian; Kashubian; Rusyn; Silesian; Old Church Slavonic; Serbo-Croatian
language|Name a Romance language|Spanish; Portuguese; French; Italian; Romanian; Catalan; Galician; Occitan; Sardinian; Romansh; Friulian; Ladin; Sicilian; Neapolitan; Venetian; Corsican; Aragonese; Asturian; Walloon; Aromanian; Lombard; Piedmontese; Ligurian; Norman; Ladino
language|Name a letter of the Greek alphabet|Alpha; Beta; Gamma; Delta; Epsilon; Zeta; Eta; Theta; Iota; Kappa; Lambda; Mu; Nu; Xi; Omicron; Pi; Rho; Sigma; Tau; Upsilon; Phi; Chi; Psi; Omega
language|Name a code word of the NATO phonetic alphabet|Alfa/Alpha; Bravo; Charlie; Delta; Echo; Foxtrot; Golf; Hotel; India; Juliett/Juliet; Kilo; Lima; Mike; November; Oscar; Papa; Quebec; Romeo; Sierra; Tango; Uniform; Victor; Whiskey; X-ray/Xray; Yankee; Zulu
education|Name a university that is a member of the Ivy League|Brown; Columbia; Cornell; Dartmouth; Harvard; Princeton; University of Pennsylvania/Penn/UPenn; Yale
mountain|Name a mountain whose summit is higher than 8000 metres above sea level|Mount Everest/Everest; K2; Kangchenjunga/Kanchenjunga; Lhotse; Makalu; Cho Oyu; Dhaulagiri; Manaslu; Nanga Parbat; Annapurna; Gasherbrum; Broad Peak; Shishapangma
company|Name a Japanese car manufacturer|Toyota; Honda; Nissan; Mazda; Subaru; Mitsubishi; Suzuki; Daihatsu; Isuzu; Lexus; Infiniti; Acura; Hino; Datsun
company|Name an Italian car manufacturer|Ferrari; Lamborghini; Maserati; Fiat; Alfa Romeo; Lancia; Pagani; Abarth; Iveco; De Tomaso; Autobianchi
history|Name one of the Seven Wonders of the Ancient World|Great Pyramid of Giza/Pyramid of Giza/Great Pyramid/Pyramids of Giza; Hanging Gardens of Babylon/Hanging Gardens; Temple of Artemis; Statue of Zeus; Mausoleum at Halicarnassus/Mausoleum of Halicarnassus/Mausoleum; Colossus of Rhodes; Lighthouse of Alexandria/Pharos'''
rows, dropped = [], 0
norm = lambda groups: {normalize_text(g[0]) for g in groups}
known = [norm(json.loads(l)['answers']) for l in open('data/frozen/coverageqa.jsonl')]
for i, line in enumerate(Q.split('\n')):
    cat, q, gold = line.split('|')
    groups = [ALIAS.get(g, None) or g.split('/') for g in (x.strip() for x in gold.split(';'))]
    groups.sort(key=lambda g: -max(len(a) for a in g))  # the matcher returns the first hit: longer names first ("South Sudan" before "Sudan")
    s = norm(groups)
    assert len(s) == len(groups) >= 6, (q, len(groups))
    if max(len(s & k) / len(s | k) for k in known) >= .7:
        dropped += 1
        continue
    rows.append(dict(id=f'newq_{i:03d}', dataset='coverageqa', question=q + '.' + TAIL, category=cat, in_105_core=False, answers=groups, num_answer_groups=len(groups)))
assert len({r['question'] for r in rows}) == len(rows)
out = Path(__file__).with_name('newq.jsonl')
out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
import collections
print(len(rows), 'questions,', dropped, 'dropped as near-duplicates of CoverageQA', dict(collections.Counter(r['category'] for r in rows)), 'gold size median', sorted(len(r['answers']) for r in rows)[len(rows) // 2])
