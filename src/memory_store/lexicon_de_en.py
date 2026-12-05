"""Curated DE<->EN query lexicon for cross-lingual retrieval.

One entry per line: ``german synonyms | english synonyms``. The first word on
each side is the preferred translation; further synonyms are accepted on input
and the second one is emitted as an extra OR term. Multi-word English phrases
are allowed (``blood sugar``). Entries are lower case; umlauts are kept so the
emitted terms match FTS5's diacritic-folding tokenizer.
"""

ENTRIES = """
# family / people
familie | family
frau, ehefrau, gattin | wife
mann, ehemann, gatte | husband
ehepartner, partner, partnerin | spouse, partner
kind, kinder | child, children, kids
sohn, söhne | son
tochter, töchter | daughter
mutter, mama | mother, mom, mum
vater, papa | father, dad
eltern | parents
bruder, brüder | brother
schwester | sister
geschwister | siblings
oma, großmutter | grandmother, grandma
opa, großvater | grandfather, grandpa
großeltern | grandparents
enkel | grandchild
onkel | uncle
tante | aunt
cousin, cousine | cousin
neffe | nephew
nichte | niece
schwiegermutter | mother-in-law
schwiegervater | father-in-law
schwiegereltern | in-laws
freund, freundin | friend
nachbar, nachbarin | neighbor, neighbour
baby | baby
hochzeit | wedding
heirat, ehe | marriage
scheidung | divorce
geburt | birth
geburtstag | birthday
jahrestag | anniversary
geburtsdatum | date of birth
alter | age
name, vorname | name, first name
nachname, familienname | surname, last name
adresse, anschrift | address
wohnort | residence
telefon, handy, telefonnummer | phone, mobile
vorliebe, präferenz, bevorzugung | preference
bevorzugt, lieblings | preferred, favorite, favourite
gewohnheit | habit
hobby | hobby
haustier | pet
hund | dog
katze | cat
# health / diabetes
gesundheit | health
krankheit, erkrankung | illness, disease
diagnose | diagnosis
therapie, behandlung | therapy, treatment
arzt, ärztin | doctor, physician
hausarzt | general practitioner
facharzt | specialist
zahnarzt | dentist
augenarzt | ophthalmologist, eye doctor
kinderarzt | pediatrician
krankenhaus, klinik | hospital, clinic
praxis | practice
termin | appointment
untersuchung | examination, checkup
befund | findings, report
rezept | prescription
medikament, arznei | medication, medicine
tablette | pill, tablet
dosis, dosierung | dose, dosage
blutzucker | blood sugar, glucose
zucker | sugar
insulin | insulin
pumpe, insulinpumpe | pump, insulin pump
sensor | sensor
messung, messwert | measurement, reading
blutdruck | blood pressure
blut | blood
blutgruppe | blood type
blutbild, laborwerte | blood count, lab results
labor | laboratory, lab
allergie | allergy
unverträglichkeit | intolerance
impfung | vaccination
impfpass | vaccination record
gewicht | weight
größe | height, size
ernährung | nutrition, diet
kalorien | calories
kohlenhydrate | carbohydrates, carbs
mahlzeit, essen | meal, food
frühstück | breakfast
mittagessen | lunch
abendessen | dinner
schlaf | sleep
schmerz, schmerzen | pain
kopfschmerzen | headache
erkältung | cold
grippe | flu
fieber | fever
verletzung | injury
operation | surgery
notfall | emergency
krankmeldung, krankschreibung | sick note
auge, augen | eye, eyes
zahn, zähne | tooth, teeth
brille | glasses
herz | heart
niere | kidney
schwangerschaft | pregnancy
# house / property / finance / contracts
haus | house, home
wohnung | apartment, flat
eigentum, immobilie | property, real estate
grundstück | plot, land
miete | rent
mieter | tenant
vermieter | landlord
kauf | purchase
verkauf | sale
kaufvertrag | purchase contract
bau, neubau | construction, new build
bauträger | developer
abriss | demolition
renovierung, sanierung | renovation
handwerker | tradesman, contractor
heizung | heating
strom | electricity, power
gas | gas
wasser | water
garten | garden
dach | roof
keller | basement
küche | kitchen
bad, badezimmer | bathroom
garage | garage
schlüssel | key
umzug | move, relocation
nebenkosten | utilities, service charges
grundsteuer | property tax
finanzierung | financing
kredit, darlehen | loan, credit
hypothek, baufinanzierung | mortgage
hauptkredit | main loan
zins, zinsen | interest
tilgung | repayment
rate, raten | installment, rate
bank | bank
konto | account
girokonto | checking account
sparkonto | savings account
sparkasse | savings bank
überweisung | transfer, bank transfer
lastschrift | direct debit
dauerauftrag | standing order
kontoauszug | bank statement
zahlung | payment
gebühr, gebühren | fee, fees
kosten | costs, cost
preis | price
betrag | amount
summe | total, sum
geld | money
gehalt, lohn | salary, wage
einkommen | income
ausgaben | expenses
frist | deadline
budget | budget
steuer, steuern | tax, taxes
steuererklärung | tax return
einkommensteuer | income tax
finanzamt | tax office
steuerbescheid | tax assessment
rente | pension
altersvorsorge | retirement savings
depot | brokerage account, portfolio
aktie, aktien | stock, shares
fonds | fund
investition | investment
schulden | debt
rechnung | invoice, bill
quittung, beleg | receipt
bestellung | order
lieferung | delivery
erstattung, rückerstattung | refund, reimbursement
rückgabe | return
garantie, gewährleistung | warranty, guarantee
vertrag | contract, agreement
vereinbarung | agreement
kündigung | cancellation, termination
verlängerung | renewal, extension
laufzeit | term, duration
angebot | offer, quote
antrag | application
formular | form
unterschrift | signature
dokument, unterlagen | document, documents
bescheinigung, nachweis | certificate, proof
urkunde | certificate
abo, abonnement | subscription
mitgliedschaft | membership
leasing | lease, leasing
mahnung | reminder, dunning
# car / mobility
auto, wagen, fahrzeug, pkw | car, vehicle
führerschein | driving license, driver's license
werkstatt | garage, workshop
inspektion, wartung | inspection, maintenance
reparatur | repair
reifen | tires, tyres
winterreifen | winter tires
tüv, hauptuntersuchung | vehicle inspection, mot
zulassung | registration
kennzeichen | license plate, number plate
tankstelle | gas station, petrol station
tanken | refuel
benzin | petrol, gasoline
ladestation, wallbox | charging station, wallbox
elektroauto | electric car
unfall | accident
schaden | damage
parken | parking
fahrrad | bicycle, bike
zug, bahn | train, railway
bahnhof | station
flug | flight
flughafen | airport
# insurance
versicherung | insurance
krankenversicherung, krankenkasse | health insurance
haftpflicht, haftpflichtversicherung | liability insurance
hausratversicherung | home contents insurance
wohngebäudeversicherung | building insurance
kfz-versicherung, autoversicherung | car insurance
lebensversicherung | life insurance
unfallversicherung | accident insurance
rechtsschutz | legal protection insurance
berufsunfähigkeit | disability insurance
police, versicherungsschein | policy
beitrag | premium, contribution
selbstbeteiligung | deductible, excess
schadensmeldung | claim
leistung | benefit, coverage
# school / childcare
schule | school
grundschule | primary school, elementary school
gymnasium | high school, grammar school
kita, kindergarten | daycare, kindergarten, nursery
hort | after-school care
krippe | creche, nursery
lehrer, lehrerin | teacher
erzieher, erzieherin | educator, caregiver
klasse | class, grade
zeugnis | report card, school report
hausaufgaben | homework
ferien | holidays, vacation
elternabend | parents evening
einschulung | school enrollment
anmeldung | registration, enrollment
betreuung | care, childcare
elterngeld | parental allowance
elternzeit | parental leave
kindergeld | child benefit
universität, uni, hochschule | university
studium | studies
ausbildung | training, apprenticeship
kurs | course
prüfung | exam, test
# work
arbeit, job | work, job
arbeitgeber | employer
arbeitnehmer | employee
firma, unternehmen | company
kollege, kollegin | colleague
chef, vorgesetzter | boss, manager
team | team
projekt | project
besprechung, meeting | meeting
urlaub | vacation, leave
gehaltsabrechnung, lohnabrechnung | payslip, pay slip
arbeitsvertrag | employment contract
bewerbung | job application
kündigungsfrist | notice period
homeoffice | remote work, home office
dienstreise | business trip
aufgabe | task
ziel | goal
frist | deadline
bericht | report
protokoll | minutes, log
entscheidung | decision
einstellung | setting, setup
# travel
reise | trip, travel
urlaubsreise | vacation trip
buchung | booking, reservation
hotel | hotel
unterkunft | accommodation
reisepass, pass | passport
personalausweis, ausweis | id card, identity card
visum | visa
gepäck | luggage, baggage
koffer | suitcase
ticket, fahrkarte | ticket
ziel, reiseziel | destination
strand | beach
berg, berge | mountain, mountains
stadt | city, town
land | country
meer | sea
# tech / assistant / computing
rechner, computer | computer
laptop | laptop
server | server
festplatte | hard drive, disk
speicher | storage, memory
gedächtnis, erinnerung | memory
datei, dateien | file, files
ordner, verzeichnis | folder, directory
pfad | path
sicherung, backup | backup
wiederherstellung | restore, recovery
passwort, kennwort | password
zugang, zugangsdaten | access, credentials
schlüssel | key
netzwerk | network
drucker | printer
bildschirm | screen, display
handy, smartphone | phone, smartphone
einstellungen | settings
konfiguration | configuration, config
aktualisierung, update | update
installation | installation, install
fehler | error, bug
fehlermeldung | error message
problem | problem, issue
lösung | solution, fix
korrektur, berichtigung | correction, fix
änderung | change
anpassung | adjustment, customization
neustart | restart, reboot
absturz | crash
modell | model
suche, recherche | search
suchanfrage, anfrage | query, request
ergebnis, ergebnisse | result, results
index | index
übersetzung | translation
sprache | language
auswertung | evaluation
bewertung | rating, review
test | test
prüfung | check, review
überprüfung | verification, review
freigabe | approval, release
genehmigung | approval, permission
berechtigung | permission
benutzer, nutzer | user
konto | account
nachricht, nachrichten | message, messages
e-mail, mail | email, mail
postfach | mailbox, inbox
anhang | attachment
kalender | calendar
erinnerung | reminder
aufgabenliste | todo list
notiz, notizen | note, notes
tagebuch | diary, journal
zusammenfassung | summary
übersicht | overview
anleitung | guide, instructions
dokumentation | documentation
vorlage | template
gehostet | hosted
selbstgehostet | self-hosted
dashboard | dashboard
oberfläche | interface, ui
ansicht | view
seite | page
verlauf | history
sitzung | session
kosten | cost
abrechnung | billing
lizenz | license
anbieter | provider, vendor
dienst | service
schnittstelle | interface, api
# time / status / misc
aktuell, derzeit, momentan, gerade | current, currently
heute | today
gestern | yesterday
morgen | tomorrow
woche | week
monat | month
jahr | year
datum | date
uhrzeit, zeit | time
letzte, letzter, letztes | last, latest
nächste, nächster, nächstes | next
alt | old
neu, neue, neuer, neues | new
geplant, plan | planned, plan
erledigt | done, completed
offen | open, pending
status | status
""".strip()
