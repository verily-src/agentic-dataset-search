"""The worked examples in the judges' prompts.

Each judge has one example per grade. The candidates are real and the queries
are made up, so a judge never sees a pair it may be asked to grade. Part of
the judges' source hash.
"""

# A card's lines are shown as the judge sees them, so they are not wrapped.
# ruff: noqa: E501

import dataclasses
import json

from agentic_dataset_search.benchmarks import data_loader


@dataclasses.dataclass(frozen=True)
class Example:
    """One graded pair, in the layout of a request and its verdict."""

    query: str
    card: str
    quotes: tuple[str, ...]
    reasoning: str
    grade: int

    def render(self) -> str:
        """Returns the example as the prompt shows it."""
        verdict = json.dumps(
            {
                "quotes": self.quotes,
                "reasoning": self.reasoning,
                "grade": self.grade,
            },
            ensure_ascii=False,
        )
        return (
            f"<example>\n{self.card}\n\nQuery: {self.query}\n\n{verdict}\n"
            "</example>"
        )


# Dataset 27451. A dataset about the topic.
_ACORDAR_ABOUT = Example(
    query="noise complaints in Kansas City",
    card="""\
<candidate id="27451">
<metadata>
<title>Noise Complaints Since 2015</title>
<description>This data set contains call record data from the 311 call center in Kansas City,
                MO. This dataset used to be published under the name "KCMOPS311". This name was changed to make the dataset name more reflective of it's contents.</description>
<author>Kate Bender</author>
<tags>environment;kcmops311;high value;bdkc;service requests;311</tags>
</metadata>
<fields>
creation_date
case_id
member
rowID
type
</fields>
<matching_fields></matching_fields>
<instances>
None match the query. These are a random sample.
subject: row-snxa~nsaw.5uwx | creation_date: 2015-02-01T00:00:00 | case_id: 7 | member: nwy2-tsru | rowID: row-snxa~nsaw.5uwx | type: nwy2-tsru
subject: row-igc6_jdtj.vtte | creation_date: 2015-07-01T00:00:00 | case_id: 37 | member: nwy2-tsru | rowID: row-igc6_jdtj.vtte | type: nwy2-tsru
</instances>
</candidate>""",
    quotes=(
        "<title>Noise Complaints Since 2015</title>",
        "<description>This data set contains call record data from the 311 call center in Kansas City,",
    ),
    reasoning=(
        "The dataset holds the noise complaint calls to Kansas City's 311 "
        "call center since 2015. It is about the query's topic."
    ),
    grade=2,
)

# Dataset 1674. Information on the topic inside a broader dataset.
_ACORDAR_BROADER = Example(
    query="restaurant licences in New Orleans",
    card="""\
<candidate id="1674">
<metadata>
<title>Historical Occupational Business Licenses 2014</title>
<description>Historical list of businesses operating in New Orleans with valid occupational licenses during calendar year 2014.</description>
<tags>business;license;</tags>
</metadata>
<fields>
state
businessname
mailzip
ownername
mailstate
member
streetname
city
rowID
businessstartdate
mailaddress
address
mailcity
businesstype
streetsuffix
streetnumber
zip
latitude
location
longitude
phonenumber
businessclosedate
suite
streetdirection
mailsuite
</fields>
<matching_fields></matching_fields>
<instances>
473 match the query. These are 2 matches.
subject: row-rfnn.sui4.qbgs | city: NEW ORLEANS | mailstate: LA | latitude: 29.953164906182494 | businessname: HOLIDAY INN DTN SUPERDOME | mailcity: NEW ORLEANS | businesstype: 1105 - FULL SVC RESTAURANTS (TABLE SERVICE) | +15 more fields
subject: row-z7by_7gdn.85ze | streetname: ORLEANS | city: NEW ORLEANS | mailcity: NEW ORLEANS | businesstype: 1105 - FULL SVC RESTAURANTS (TABLE SERVICE) | streetnumber: 2301 | address: 2301 ORLEANS AVE | +14 more fields
</instances>
</candidate>""",
    quotes=(
        "<description>Historical list of businesses operating in New Orleans with valid occupational licenses during calendar year 2014.</description>",
        "subject: row-rfnn.sui4.qbgs | city: NEW ORLEANS | mailstate: LA | latitude: 29.953164906182494 | businessname: HOLIDAY INN DTN SUPERDOME | mailcity: NEW ORLEANS | businesstype: 1105 - FULL SVC RESTAURANTS (TABLE SERVICE) | +15 more fields",
    ),
    reasoning=(
        "The dataset lists every business that held an occupational "
        "licence in New Orleans in 2014, and some of its records are "
        "restaurants. It holds information on restaurant licences but is "
        "about something broader."
    ),
    grade=1,
)

# Dataset 74912. Left open by the definition: the query's subject, for
# another place and period. Each judge grades it by its stance.
_ACORDAR_OPEN_QUERY = "Boston public library branch visits 2018"

# The card both judges see for it.
_ACORDAR_OPEN_CARD = """\
<candidate id="74912">
<metadata>
<title>New York Public Library (NYPL) Branch Services from 7-2010 to 6-2011</title>
<description>New York Public Library (NYPL) branch services from July 2010 to June 2011,
                      by borough,
                      network,
                      program,
                      attendance,
                      and more.</description>
<author>NYC OpenData</author>
<tags>education;recreation;community;culture;libraries</tags>
</metadata>
<fields>
branch
boro_central_library
member
rowID
_reference_transactions_juvenile
circulation_juvenile
_reference_transactions_adult
_reference_transactions
weekly_hours_of_public_service
_total_program
juvenile_attendance
_reference_transactions_young_adult
circulation
adult_attendance
circulation_young_adult
adult_program
_total_attendance
outreach_services_program
young_adult_attendance
young_adult_program
juvenile_program
circulation_adult
outreach_services_attendance
network
</fields>
<matching_fields>
branch
boro_central_library
weekly_hours_of_public_service
</matching_fields>
<instances>
27 match the query. These are 2 matches.
subject: row-7hya_7e5c.v7tj | outreach_services_attendance: 1739 | network: Bronx Library Center Network | young_adult_program: 132 | circulation: 234313 | young_adult_attendance: 1456 | _reference_transactions: 82420 | +18 more fields
subject: row-t28x_3fxe_ewmq | juvenile_program: 133 | _total_program: 176 | weekly_hours_of_public_service: 46 | _reference_transactions: 50037 | network: Bronx Library Center Network | _reference_transactions_young_adult: 7423 | +18 more fields
</instances>
</candidate>"""

# The missing judge grades the open case down.
_ACORDAR_OPEN_DOWN = Example(
    query=_ACORDAR_OPEN_QUERY,
    card=_ACORDAR_OPEN_CARD,
    quotes=(
        "<title>New York Public Library (NYPL) Branch Services from 7-2010 to 6-2011</title>",
    ),
    reasoning=(
        "The dataset reports library branch services, which is the "
        "query's subject, but for the New York Public Library in 2010 "
        "and 2011. It does not fit the whole query, so grading down, it "
        "is not relevant."
    ),
    grade=0,
)

# The spurious judge grades the open case up.
_ACORDAR_OPEN_UP = Example(
    query=_ACORDAR_OPEN_QUERY,
    card=_ACORDAR_OPEN_CARD,
    quotes=(
        "<title>New York Public Library (NYPL) Branch Services from 7-2010 to 6-2011</title>",
    ),
    reasoning=(
        "The dataset reports library branch services, including "
        "attendance by branch, which is the query's subject. It covers "
        "New York in 2010 and 2011, so it does not fit the whole query, "
        "but grading up, it is partially relevant."
    ),
    grade=1,
)

# Dataset 45348. A shared word used in another sense.
_ACORDAR_OTHER_SENSE = Example(
    query="trunk road traffic counts",
    card="""\
<candidate id="45348">
<metadata>
<title>Missouri First Reports of Injury by Body Parts - Trunk</title>
<description>First reports of injury filed reporting an injury to the trunk.</description>
<author>Jolene</author>
<tags>froi;employment;injury;labor</tags>
</metadata>
<fields>
internal_organs
disc
month
multiple_trunk
recordid
pelvis
year
lungs
rowID
lumbar_or_sacral_vertebrae
abdomen_including_groin
sacrum_and_coccyx
type
heart
chest
lower_back_area
buttocks
member
upper_back_area
spinal_cord
</fields>
<matching_fields>
multiple_trunk
</matching_fields>
<instances>
None match the query. These are a random sample.
subject: 112005 | pelvis: 11 | year: 2005 | lumbar_or_sacral_vertebrae: 17 | abdomen_including_groin: 143 | buttocks: 15 | upper_back_area: 150 | +14 more fields
subject: 52011 | sacrum_and_coccyx: 16 | buttocks: 12 | chest: 124 | internal_organs: 22 | abdomen_including_groin: 116 | lungs: 28 | +14 more fields
</instances>
</candidate>""",
    quotes=(
        "<title>Missouri First Reports of Injury by Body Parts - Trunk</title>",
        "<description>First reports of injury filed reporting an injury to the trunk.</description>",
    ),
    reasoning=(
        "Trunk here is a part of the body, not a kind of road. The records "
        "count workplace injuries by body part, so a report on trunk road "
        "traffic counts would use nothing in it."
    ),
    grade=0,
)

# Table table_10280. The information asked for, under other column names.
_PNEUMA_OTHER_WORDING = Example(
    query="Which teams did the player score against in European Championship qualifying matches?",
    card="""\
<candidate id="table_10280">
<metadata>
<purpose>The dataset was created to track and record the results of various sports matches, specifically focusing on the date, venue, opponent, score, and outcome (win or loss) of each game. The specific task in mind was to provide a comprehensive record of the matches played in a particular competition, allowing for easy analysis and visualization of the teams' performance over time. The dataset aims to fill the gap of having a centralized and organized repository of match results, making it easier to identify trends, patterns, and insights that can inform strategic decisions or improve team performance.</purpose>
<creator>I created the dataset on behalf of the "Sports Analytics Research Group" at the "University of Sports Science".</creator>
<instances>The instances that comprise the dataset represent sports matches, specifically soccer matches. There is only one type of instance, which is a soccer match, and each row in the table represents a unique match. The columns provide information about each match, including the date, venue, opponent, score, result, and competition.</instances>
<instance_count>There are 5 instances in total.</instance_count>
<7 more datasheet answers, left out of this example>
</metadata>
<fields>
#
Date
Venue
Opponent
Score
Result
Competition
</fields>
<matching_fields>
Score
</matching_fields>
<instances>
None match the query. These are a random sample.
#: 1. | Date: 13 June 2015 | Venue: Parken Stadium, Copenhagen, Denmark | Opponent: Serbia | Score: 1–0 | Result: 2–0 | Competition: UEFA Euro 2016 qualification
#: 5. | Date: 16 June 2018 | Venue: Mordovia Arena, Saransk, Russia | Opponent: Peru | Score: 1–0 | Result: 1–0 | Competition: 2018 FIFA World Cup
</instances>
</candidate>""",
    quotes=(
        "#: 1. | Date: 13 June 2015 | Venue: Parken Stadium, Copenhagen, Denmark | Opponent: Serbia | Score: 1–0 | Result: 2–0 | Competition: UEFA Euro 2016 qualification",
    ),
    reasoning=(
        "Opponent holds the teams the goals were scored against, and "
        "Competition says which matches were European Championship "
        "qualifiers. The column names differ from the question's words "
        "but hold what it asks for."
    ),
    grade=1,
)

# Table table_1113. Left open by the definition: the table answers part of
# the question. Each judge grades it by its stance.
_PNEUMA_OPEN_QUERY = "What were the date, venue and attendance of the match against Belgrano A.C.?"

# The card both judges see for it.
_PNEUMA_OPEN_CARD = """\
<candidate id="table_1113">
<metadata>
<purpose>The dataset was created to track and analyze the performance of a sports team, specifically their scores and opponents, over a 12-game season. The specific task in mind was to identify trends, patterns, and correlations between the team's performance and various factors such as the opponent, city, and venue. The dataset aims to fill the gap in understanding the team's strengths and weaknesses, as well as identifying areas for improvement, in order to inform strategic decisions and optimize future performance.</purpose>
<creator>I created the dataset on behalf of the "Sports Analytics Research Group" at the "University of Sports Management".</creator>
<instances>The instances that comprise the dataset represent sports matches, specifically soccer games. There is only one type of instance, which is a soccer match, and each row represents a unique match. The columns provide information about each match, including the date, rival team, score, city where the match was played, and the venue where it was held.</instances>
<instance_count>There are 12 instances in total.</instance_count>
<7 more datasheet answers, left out of this example>
</metadata>
<fields>
#
Date
Rival
Score
City
Venue
</fields>
<matching_fields>
Date
Venue
</matching_fields>
<instances>
1 matches the query. The first 1 below is the match, the other 1 is a random sample.
#: 1 | Date: 8 Aug | Rival: Belgrano A.C. | Score: 29–14 | City: Buenos Aires | Venue: Gimnasia y Esgrima
#: 6 | Date: 26 Aug | Rival: Combinado Eva Perón | Score: 22–0 | City: Buenos Aires | Venue: Gimnasia y Esgrima
</instances>
</candidate>"""

# The missing judge grades the open case down.
_PNEUMA_OPEN_DOWN = Example(
    query=_PNEUMA_OPEN_QUERY,
    card=_PNEUMA_OPEN_CARD,
    quotes=(
        "#: 1 | Date: 8 Aug | Rival: Belgrano A.C. | Score: 29–14 | City: Buenos Aires | Venue: Gimnasia y Esgrima",
    ),
    reasoning=(
        "The row for the match against Belgrano A.C. gives its date and "
        "venue, but the table has no attendance column. It does not "
        "answer every part of the question, so grading down, it is not "
        "relevant."
    ),
    grade=0,
)

# The spurious judge grades the open case up.
_PNEUMA_OPEN_UP = Example(
    query=_PNEUMA_OPEN_QUERY,
    card=_PNEUMA_OPEN_CARD,
    quotes=(
        "#: 1 | Date: 8 Aug | Rival: Belgrano A.C. | Score: 29–14 | City: Buenos Aires | Venue: Gimnasia y Esgrima",
    ),
    reasoning=(
        "The row for the match against Belgrano A.C. gives its date and "
        "venue, which is most of what the question asks for. Only the "
        "attendance is missing, so grading up, it is relevant."
    ),
    grade=1,
)

# Table table_2210. Shared words, without the information asked for.
_PNEUMA_ABSENT = Example(
    query="Who scored the goals in the match against Oldham Athletic?",
    card="""\
<candidate id="table_2210">
<metadata>
<purpose>The dataset was created to track and record the results of a series of sports matches, specifically rugby games, played by a particular team over a period of time. The specific task in mind was to analyze and visualize the team's performance, including their wins, losses, and scores, across different venues and against various opponents. The dataset aims to fill a gap in the team's historical records, providing a comprehensive and organized repository of their match results.</purpose>
<creator>I am the creator of the dataset, and I represent the Sports Analytics Department of the XYZ University.</creator>
<instances>The instances that comprise the dataset represent individual football matches, with each row representing a single match. There is only one type of instance, which is a football match, and the columns provide information about each match, including the date, venue, opposition team, score, and competition.</instances>
<instance_count>There are 11 instances in total.</instance_count>
<7 more datasheet answers, left out of this example>
</metadata>
<fields>
Date
Venue
Opposition
Score
Competition
</fields>
<matching_fields>
Score
</matching_fields>
<instances>
1 matches the query. The first 1 below is the match, the other 1 is a random sample.
Date: 15 Apr 1989 | Venue: Boundary Park | Opposition: Oldham Athletic | Score: 2–2 | Competition: Division 2
Date: 24 Feb 1990 | Venue: Roker Park | Opposition: Brighton and Hove Albion F.C. | Score: 2–1 | Competition: Division 2
</instances>
</candidate>""",
    quotes=(
        "Date: 15 Apr 1989 | Venue: Boundary Park | Opposition: Oldham Athletic | Score: 2–2 | Competition: Division 2",
    ),
    reasoning=(
        "The table has a row for the match against Oldham Athletic, but "
        "Score holds the result of the match. No column names a player, so "
        "the table cannot say who scored."
    ),
    grade=0,
)

# Each judge's examples, by the judge's name. Each set has one example per
# grade.
_EXAMPLES: dict[data_loader.Benchmark, dict[str, tuple[Example, ...]]] = {
    "acordar": {
        "missing": (_ACORDAR_ABOUT, _ACORDAR_BROADER, _ACORDAR_OPEN_DOWN),
        "spurious": (_ACORDAR_ABOUT, _ACORDAR_OPEN_UP, _ACORDAR_OTHER_SENSE),
    },
    "pneuma": {
        "missing": (_PNEUMA_OTHER_WORDING, _PNEUMA_OPEN_DOWN),
        "spurious": (_PNEUMA_OPEN_UP, _PNEUMA_ABSENT),
    },
}


def examples(benchmark: data_loader.Benchmark, judge: str) -> str:
    """Returns the named judge's examples, one per grade."""
    return "\n\n".join(
        example.render() for example in _EXAMPLES[benchmark][judge]
    )
